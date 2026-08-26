"""Hardware-constrained acquisition mask, learned jointly with the network via an STE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn as nn


@dataclass
class MaskConfig:
    """
    Hardware sub-sampling constraint.

    total_channels   : array size (128).
    active_channels  : how many can be digitised in one pulse (96 or 64).
    mode             : which topology constraint the learned layout must satisfy.

      "global" : top-k over all 128. Matches the original blueprint. NOT realisable on a
                 4x32 AFE -- keep it only as an upper-bound ablation.
      "afe"    : top-(active/4) inside each 32-channel AFE group. Balances board load.
      "block"  : top-(active/32) inside each group of 4 adjacent channels. RECOMMENDED.

    Why "block" is the default: the 32-track bottleneck and the 1x4 pixel-shuffle already
    hard-code a period-4 decomposition of the aperture -- bottleneck track i owns physical
    channels [4i..4i+3]. `block` mode makes the mask agree with that decomposition, so every
    track sees exactly `active/32` measured channels. It also implies `afe` balance for free
    (8 off per 32-channel board at active=96) and bounds the longest run of dead channels at
    2 instead of a possible 32.

    The tradeoff is explicit: `block` removes the wide contiguous gaps that motivated
    dilation 4 in the first place. Dilation then buys receptive field for steep wavefront
    slopes rather than gap bridging, which is still worth having. To study wide gaps, use
    mode="afe", or mode="block" with block_size=8.

    always_on / always_off pin channels (reserve the aperture centre, exclude known-dead
    elements). Both are enforced before the top-k.
    """

    total_channels: int = 128
    active_channels: int = 96
    mode: str = "block"
    afe_group_size: int = 32
    block_size: int = 4
    always_on: Sequence[int] = field(default_factory=tuple)
    always_off: Sequence[int] = field(default_factory=tuple)
    ste: str = "identity"          # "identity" (spec) | "reparam" (sigmoid surrogate)
    tau: float = 0.5               # temperature for the reparam surrogate
    normalize_grad: bool = True    # divide the mask gradient by B*2*T
    trainable: bool = True         # False: pin layout (e.g. published deep-interp keep_idx)
    randomize: bool = False
    # Draw a fresh AFE-legal layout on every *training* forward, while eval keeps the pinned
    # one. Trains one network that works under any legal layout instead of memorising a single
    # keep pattern -- the "random skip training" that made sparse RF interpolation robust to
    # unseen sparsity in Wang et al. (SPIE 2025). Requires a pinned layout for eval, so use it
    # with data.mask_policy=random, which pins the task keep_idx and sets this flag.
    hide_k: int = 0
    # SSDU densify: after the pinned measured layout, drop `hide_k` of those measured
    # channels from the *applied* mask. The hidden slots have GT (they were measured) so
    # they supply the only honest NMSE when odd-slot labels do not exist. 0 disables.

    @property
    def group_size(self) -> int:
        if self.mode == "global":
            return self.total_channels
        if self.mode == "afe":
            return self.afe_group_size
        if self.mode == "block":
            return self.block_size
        raise ValueError(f"unknown mask mode {self.mode!r}")

    @property
    def num_groups(self) -> int:
        return self.total_channels // self.group_size

    @property
    def active_per_group(self) -> int:
        return self.active_channels // self.num_groups

    def validate(self) -> None:
        if self.total_channels % self.group_size:
            raise ValueError("total_channels must be divisible by group_size")
        if self.active_channels % self.num_groups:
            raise ValueError(
                f"active_channels={self.active_channels} is not divisible by "
                f"num_groups={self.num_groups}; the per-group budget would be fractional"
            )
        k, g = self.active_per_group, self.group_size
        if not 0 < k <= g:
            raise ValueError(f"per-group budget {k} outside (0, {g}]")
        on, off = set(self.always_on), set(self.always_off)
        if on & off:
            raise ValueError(f"channels in both always_on and always_off: {sorted(on & off)}")
        for gi in range(self.num_groups):
            lo, hi = gi * g, (gi + 1) * g
            n_on = sum(lo <= i < hi for i in on)
            n_off = sum(lo <= i < hi for i in off)
            if n_on > k:
                raise ValueError(f"group {gi}: {n_on} always_on channels exceed budget {k}")
            if n_off > g - k:
                raise ValueError(f"group {gi}: {n_off} always_off channels exceed {g-k} slots")


class GroupedTopKSTE(torch.autograd.Function):
    """
    Forward : hard binary mask with exactly `k` ones inside every contiguous group of
              `group_size` channels (hence exactly `active_channels` ones overall).
    Backward: identity. The top-k threshold has zero gradient almost everywhere, so the STE
              substitutes the incoming gradient, which is what lets the layout co-optimise
              with the reconstruction network.

    `grad_scale` compensates for the mask being broadcast over batch, I/Q and fast time:
    autograd sums the gradient over all three, so without rescaling the mask gradient grows
    with batch size and record length and no single learning rate works across settings.
    """

    @staticmethod
    def forward(ctx, weights: torch.Tensor, group_size: int, k: int, grad_scale: float):
        ctx.grad_scale = grad_scale
        grouped = weights.reshape(-1, weights.shape[-1] // group_size, group_size)
        mask = torch.zeros_like(grouped)
        _, idx = torch.topk(grouped, k=k, dim=-1)
        mask.scatter_(dim=-1, index=idx, value=1.0)
        return mask.reshape_as(weights)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.grad_scale, None, None, None


class HardwareConstrainedMaskLayer(nn.Module):
    """
    Learns which `active_channels` of `total_channels` the AFE should digitise, subject to a
    per-group budget, and applies the resulting hard mask to the fully sampled input.
    """

    def __init__(self, cfg: MaskConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.mask_weights = nn.Parameter(torch.randn(1, cfg.total_channels) * 0.1)

        bias = torch.zeros(1, cfg.total_channels)
        if cfg.always_on:
            bias[0, list(cfg.always_on)] = 1e4
        if cfg.always_off:
            bias[0, list(cfg.always_off)] = -1e4
        self.register_buffer("pin_bias", bias)
        self.register_buffer("frozen_mask", torch.empty(0))
        self.register_buffer("eval_hide_idx", torch.empty(0, dtype=torch.long))
        self._last_mask: Optional[torch.Tensor] = None
        self._last_hidden: Optional[torch.Tensor] = None

    @property
    def is_frozen(self) -> bool:
        return bool(self.frozen_mask.numel())

    @property
    def last_mask(self) -> torch.Tensor:
        """The layout the most recent forward actually applied.

        Same as `hard_mask()` for pinned and STE layouts, but under `randomize` the applied
        layout is deliberately not the pinned one, and the churn metric has to see that.
        """
        return self.hard_mask() if self._last_mask is None else self._last_mask.clone()

    @property
    def last_hidden(self) -> torch.Tensor:
        """Channels hidden this forward for SSDU (zeros if hide_k=0). [1, N]."""
        n = self.cfg.total_channels
        if self._last_hidden is None:
            return torch.zeros(1, n, device=self.mask_weights.device)
        return self._last_hidden.clone()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # `frozen_mask` is empty until a layout is pinned and [1, N] afterwards, so a
        # checkpoint saved after freezing cannot be loaded into a fresh model without
        # resizing the buffer first. Doing it here fixes every load path at once.
        key = prefix + "frozen_mask"
        if key in state_dict and state_dict[key].shape != self.frozen_mask.shape:
            self.frozen_mask = state_dict[key].detach().clone().to(self.mask_weights.device)
        hide_key = prefix + "eval_hide_idx"
        if hide_key in state_dict and state_dict[hide_key].shape != self.eval_hide_idx.shape:
            self.eval_hide_idx = state_dict[hide_key].detach().clone().to(self.mask_weights.device)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def freeze(self, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pin the layout (for eval, baselines, or the end of training)."""
        if mask is None:
            mask = self.hard_mask()
        # Always re-register on the module device. A CPU keep_idx assigned onto a
        # CUDA model used to replace the buffer and crash the next forward.
        pinned = mask.detach().reshape(1, self.cfg.total_channels).to(
            device=self.mask_weights.device, dtype=self.mask_weights.dtype)
        self.register_buffer("frozen_mask", pinned)
        self._set_eval_hide()
        return self.frozen_mask

    def _set_eval_hide(self) -> None:
        """Pin a strided subset of currently-on channels as the val hide set."""
        k = self.cfg.hide_k
        if k <= 0:
            self.eval_hide_idx = torch.empty(0, dtype=torch.long, device=self.mask_weights.device)
            return
        on = torch.nonzero(self.frozen_mask.reshape(-1) > 0.5, as_tuple=False).flatten()
        if on.numel() == 0:
            self.eval_hide_idx = torch.empty(0, dtype=torch.long, device=on.device)
            return
        stride = max(1, on.numel() // k)
        self.eval_hide_idx = on[::stride][:k].clone().to(self.mask_weights.device)

    def unfreeze(self) -> None:
        self.frozen_mask = torch.empty(0, device=self.mask_weights.device)

    def hard_mask(self) -> torch.Tensor:
        """Current layout as [1, total_channels] of 0/1, with no autograd path."""
        if self.is_frozen:
            return self.frozen_mask.detach().reshape(1, self.cfg.total_channels).clone()
        with torch.no_grad():
            w = self.mask_weights + self.pin_bias
            return GroupedTopKSTE.apply(w, self.cfg.group_size, self.cfg.active_per_group, 1.0)

    def forward(self, full_iq: torch.Tensor):
        """full_iq: [B,2,T,N] fully sampled analytic GT -> (sparse [B,2,T,N], mask [1,N])."""
        b, ch, t, n = full_iq.shape
        if n != self.cfg.total_channels:
            raise ValueError(f"expected {self.cfg.total_channels} channels, got {n}")

        if self.cfg.randomize and self.training:
            # Not stored in frozen_mask: eval must stay on the pinned layout, so that val
            # numbers describe the layout the hardware will actually ship.
            mask = fixed_mask(self.cfg, "random").to(full_iq.device, full_iq.dtype)
        elif self.is_frozen:
            mask = self.frozen_mask.to(device=full_iq.device, dtype=full_iq.dtype)
        else:
            cfg = self.cfg
            scale = 1.0 / (b * ch * t) if cfg.normalize_grad else 1.0
            w = self.mask_weights + self.pin_bias
            mask = GroupedTopKSTE.apply(w, cfg.group_size, cfg.active_per_group, scale)
            if cfg.ste == "reparam":
                # Same forward value, but the gradient flows through a sigmoid instead of an
                # identity, which bounds it and lets you anneal tau.
                soft = torch.sigmoid((w - w.mean(dim=-1, keepdim=True)) / cfg.tau)
                mask = mask.detach() + soft - soft.detach()
            elif cfg.ste != "identity":
                raise ValueError(f"unknown ste {cfg.ste!r}")

        self._last_mask = mask.detach().reshape(1, n)
        hidden = torch.zeros(1, n, device=mask.device, dtype=mask.dtype)
        if self.cfg.hide_k > 0:
            on = torch.nonzero(self._last_mask.reshape(-1) > 0.5, as_tuple=False).flatten()
            k = min(self.cfg.hide_k, int(on.numel()))
            if k > 0:
                if self.training:
                    pick = on[torch.randperm(on.numel(), device=on.device)[:k]]
                elif self.eval_hide_idx.numel() > 0:
                    pick = self.eval_hide_idx.to(on.device)[:k]
                else:
                    stride = max(1, on.numel() // k)
                    pick = on[::stride][:k]
                hidden[0, pick] = 1.0
                mask = mask * (1.0 - hidden)
                self._last_mask = mask.detach().reshape(1, n)
        self._last_hidden = hidden
        return full_iq * mask.view(1, 1, 1, n), mask


def fixed_mask(cfg: MaskConfig, kind: str = "uniform", generator=None) -> torch.Tensor:
    """
    Reference layouts to beat. `uniform` is the aliasing-prone regular layout the STE is
    supposed to improve on; `random` is the incoherent-artefact control that isolates how
    much of the gain comes from learning the layout rather than merely breaking periodicity.

    Both respect the per-group budget, so anything this returns is AFE-legal.
    """
    cfg.validate()
    g, k, ng = cfg.group_size, cfg.active_per_group, cfg.num_groups
    mask = torch.zeros(1, cfg.total_channels)
    for gi in range(ng):
        if kind == "uniform":
            sel = torch.arange(k)
        elif kind == "random":
            sel = torch.randperm(g, generator=generator)[:k]
        else:
            raise ValueError(f"unknown baseline layout {kind!r}")
        mask[0, gi * g + sel] = 1.0
    return mask


def mask_report(mask: torch.Tensor, cfg: MaskConfig) -> dict:
    """Layout diagnostics: per-AFE occupancy and the longest run of disabled channels."""
    m = mask.detach().reshape(-1).round().to(torch.int64)
    per_afe = m.reshape(-1, cfg.afe_group_size).sum(dim=-1).tolist()
    longest, run = 0, 0
    for v in m.tolist():
        run = run + 1 if v == 0 else 0
        longest = max(longest, run)
    return {
        "active": int(m.sum()),
        "off": int(m.numel() - m.sum()),
        "per_afe_group": per_afe,
        "longest_off_run": longest,
        "off_channels": torch.nonzero(m == 0).flatten().tolist(),
    }


def export_hardware_layout(mask: torch.Tensor, cfg: MaskConfig) -> str:
    """Final layout as a per-AFE acquisition table, ready to hand to the firmware team."""
    m = mask.detach().reshape(-1).round().to(torch.int64).tolist()
    lines = [f"# learned layout: {sum(m)}/{len(m)} active, mode={cfg.mode}"]
    for gi in range(cfg.total_channels // cfg.afe_group_size):
        lo = gi * cfg.afe_group_size
        grp = m[lo: lo + cfg.afe_group_size]
        on = [lo + i for i, v in enumerate(grp) if v]
        lines.append(f"AFE{gi} ({lo:3d}-{lo + cfg.afe_group_size - 1:3d}): "
                     f"{sum(grp):2d} on  {''.join('X' if v else '.' for v in grp)}")
        lines.append(f"    enable = {on}")
    return "\n".join(lines)
