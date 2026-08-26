"""Typed configuration: nested dataclasses, YAML round-trip, dotted CLI overrides."""

from __future__ import annotations

import dataclasses
from collections import abc
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import (Any, Optional, Sequence, Union, get_args, get_origin, get_type_hints)

import yaml

from .beamformer import BeamformerConfig
from .data import DataConfig
from .diffusion import DiffusionConfig
from .geometry import ArrayGeometry
from .losses import LossConfig
from .mask import MaskConfig
from .model import NetConfig


@dataclass
class OptimConfig:
    max_steps: int = 20000
    net_lr: float = 2e-4
    mask_lr: float = 5e-2
    weight_decay: float = 1e-5
    betas: Sequence[float] = (0.9, 0.999)
    warmup_steps: int = 500
    min_lr_frac: float = 0.02        # cosine floor as a fraction of the peak LR
    grad_clip: float = 1.0
    accum_steps: int = 1
    ema_decay: float = 0.999         # 0 disables the EMA

    # Layout schedule. The mask is frozen for `mask_warmup_steps` while the network is still
    # random (its gradient would be noise, and a layout that flips every step gives the
    # convolutions a moving target), then its LR is annealed to 0 by `mask_freeze_frac` of
    # training so the layout provably settles instead of oscillating to the last step.
    mask_warmup_steps: int = 1000
    mask_freeze_frac: float = 0.8


@dataclass
class RuntimeConfig:
    device: str = "auto"             # "auto" | "cpu" | "cuda" | "cuda:1"
    precision: str = "fp32"          # "fp32" | "bf16" | "fp16"
    compile: bool = False            # torch.compile the model
    threads: Optional[int] = None    # torch.set_num_threads for CPU runs
    seed: int = 0
    deterministic: bool = False
    out_dir: str = "runs/default"
    log_every: int = 50
    val_every: int = 1000
    ckpt_every: int = 2000
    keep_last_n: int = 2
    best_metric: str = "rf_nmse_missing"
    best_mode: str = "min"
    tensorboard: bool = False
    wandb: bool = False              # online W&B when True (needs WANDB_API_KEY)
    wandb_project: str = "chanrec"
    wandb_entity: Optional[str] = None
    wandb_run: Optional[str] = None  # default: out_dir basename
    progress: bool = True
    allow_infeasible: bool = False   # train anyway when the feasibility gate fails


@dataclass
class Config:
    geometry: ArrayGeometry = field(default_factory=ArrayGeometry)
    mask: MaskConfig = field(default_factory=MaskConfig)
    net: NetConfig = field(default_factory=NetConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    beamformer: BeamformerConfig = field(default_factory=BeamformerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return _build(cls, d or {})

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """
        Load a YAML file. A `_base_` key (relative path) is merged first, so per-experiment
        files only need to state their differences. Bases may chain (A → B → base.yaml).
        """
        path = Path(path)
        return cls.from_dict(_load_yaml_chain(path))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    # ------------------------------------------------------------------ mutation
    def apply_overrides(self, overrides: Sequence[str]) -> "Config":
        """
        Apply `section.key=value` strings from the command line. Values are parsed as YAML, so
        `optim.net_lr=3e-4`, `net.dilations=[1,2,4,8]` and `runtime.compile=true` all work.
        """
        d = self.to_dict()
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"override {item!r} is not of the form section.key=value")
            key, raw = item.split("=", 1)
            node = d
            parts = key.split(".")
            for p in parts[:-1]:
                if p not in node:
                    raise KeyError(f"unknown config section {p!r} in {key!r}")
                node = node[p]
            if parts[-1] not in node:
                raise KeyError(f"unknown config key {key!r}")
            node[parts[-1]] = yaml.safe_load(raw)
        return Config.from_dict(d)

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        self.mask.validate()
        if self.mask.total_channels != self.geometry.num_channels:
            raise ValueError(
                f"mask.total_channels ({self.mask.total_channels}) must equal "
                f"geometry.num_channels ({self.geometry.num_channels})"
            )
        if self.runtime.precision not in ("fp32", "bf16", "fp16"):
            raise ValueError(f"unknown precision {self.runtime.precision!r}")
        if self.runtime.best_mode not in ("min", "max"):
            raise ValueError("runtime.best_mode must be 'min' or 'max'")
        if self.optim.accum_steps < 1:
            raise ValueError("optim.accum_steps must be >= 1")
        if not 0.0 <= self.optim.mask_freeze_frac <= 1.0:
            raise ValueError("optim.mask_freeze_frac must be in [0, 1]")
        if self.data.source in ("deep_interp", "deep_interp_3ch"):
            if not self.data.release_root:
                raise ValueError(f"data.release_root is required when source={self.data.source!r}")
            if self.data.mask_policy not in ("learn", "fixed", "random", "hide_evens"):
                raise ValueError(f"unknown data.mask_policy {self.data.mask_policy!r}")
            if self.data.mask_policy in ("fixed", "random", "hide_evens") and not self.data.task:
                raise ValueError(
                    f"data.mask_policy={self.data.mask_policy!r} requires data.task "
                    f"(the layout that validation and the baselines are scored on)")
            if self.data.mask_policy == "hide_evens" and self.data.hide_k < 1:
                raise ValueError("data.mask_policy='hide_evens' needs data.hide_k >= 1")
            if self.data.source == "deep_interp_3ch" and self.net.n_angles != 3:
                raise ValueError(
                    "source='deep_interp_3ch' yields [6,T,N] stacks; set net.n_angles=3")
            if self.geometry.num_time_samples != 204:
                # Soft check — freeze contract is 204; allow override but warn via summary.
                pass
        if self.loss.cascade_ckpt:
            if self.data.mask_policy != "fixed":
                raise ValueError(
                    "cascade needs data.mask_policy=fixed so the 64-keep stays a subset "
                    "of the 96-keep (random 64 can include n%4==3, which is stage 2's hole)")
            if self.loss.cascade_unfreeze_step >= self.optim.max_steps:
                raise ValueError(
                    f"loss.cascade_unfreeze_step ({self.loss.cascade_unfreeze_step}) is not "
                    f"before optim.max_steps ({self.optim.max_steps}); stage 2 would never "
                    f"train. Use 0 to keep it frozen on purpose.")
        elif self.loss.w_cascade > 0 or self.loss.cascade_unfreeze_step:
            raise ValueError("loss.w_cascade / cascade_unfreeze_step need loss.cascade_ckpt")
        if self.loss.teacher_ckpt:
            if self.net.n_angles != 3:
                raise ValueError(
                    "loss.teacher_ckpt needs net.n_angles=3 — kit teachers consume "
                    "Zero/Neg/Pos as a 6-channel stack")
            if self.loss.w_teacher_env <= 0 and self.loss.w_teacher_iq <= 0:
                raise ValueError("teacher_ckpt is set but both w_teacher_env and w_teacher_iq are 0")
            # Prod lerp phase is below chance. Do not stack it with a kit teacher.
            if self.loss.w_prod_env > 0 and (
                self.loss.w_teacher_env > 0 or self.loss.w_teacher_iq > 0
            ):
                raise ValueError(
                    "do not stack w_prod_env with teacher_*; prod dominates and "
                    "its phase is uninformative. Set w_prod_env=0."
                )
            # On the recovery tasks every distilled slot has GT, so the teacher is a biased
            # target competing with L_iq. That is a deliberate trade (variance for bias) and
            # is allowed, but it must not out-weigh the labels.
            if self.loss.w_iq > 0 and self.loss.missing_weight > 0:
                gt_w = self.loss.w_iq * self.loss.missing_weight
                kd_w = self.loss.w_teacher_env + self.loss.w_teacher_iq
                if kd_w > gt_w:
                    raise ValueError(
                        f"distillation weight ({kd_w}) exceeds the GT weight on the same "
                        f"slots (w_iq*missing_weight={gt_w}); the teacher would override "
                        f"the labels. Lower w_teacher_*, or raise w_iq.")

    def summary(self) -> str:
        lines = [
            f"geometry   : {self.geometry.describe()}",
            f"mask       : {self.mask.active_channels}/{self.mask.total_channels} active, "
            f"mode={self.mask.mode} (group {self.mask.group_size}, "
            f"{self.mask.active_per_group} on per group), ste={self.mask.ste}, "
            f"trainable={self.mask.trainable}",
            f"net        : arch={self.net.arch}, n_angles={self.net.n_angles}, "
            f"width={self.net.width}, "
            f"dilations={tuple(self.net.dilations)}, "
            f"dc={self.net.dc_mode}, feed_mask={self.net.feed_mask}, "
            f"align={self.net.align_moveout}, prod_init={self.net.prod_init}",
            f"loss       : iq={self.loss.w_iq} env={self.loss.w_env} "
            f"hidden={self.loss.w_hidden} "
            f"dtw={self.loss.w_dtw} cycle={self.loss.w_cycle} ei={self.loss.w_ei} "
            f"beam={self.loss.w_beam} coh={self.loss.w_coherence} "
            f"kspace={self.loss.w_kspace} prod_env={self.loss.w_prod_env} "
            f"(tau={self.loss.prod_tau} decay={self.loss.prod_decay_steps}) "
            f"phase={self.loss.w_phase} cascade={self.loss.cascade_ckpt or 'off'} "
            f"(w={self.loss.w_cascade} unfreeze@{self.loss.cascade_unfreeze_step or 'never'}) "
            f"teacher={self.loss.teacher_ckpt or 'off'}"
            + (f" (env={self.loss.w_teacher_env} iq={self.loss.w_teacher_iq}"
               f" decay={self.loss.teacher_decay_steps})"
               if self.loss.teacher_ckpt else ""),
            f"beamformer : {self.beamformer.num_depths} depths, F/{self.beamformer.f_number}, "
            f"{self.beamformer.apod}",
            f"data       : {self.data.source}, batch={self.data.batch_size}, "
            f"workers={self.data.num_workers}",
        ]
        if self.data.source in ("deep_interp", "deep_interp_3ch"):
            lines.append(
                f"             release={self.data.release_root}, task={self.data.task}, "
                f"mask_policy={self.data.mask_policy}, sources={list(self.data.sources)}"
            )
        lines += [
            f"optim      : {self.optim.max_steps} steps, net_lr={self.optim.net_lr}, "
            f"mask_lr={self.optim.mask_lr}, accum={self.optim.accum_steps}",
            f"runtime    : {self.runtime.device}, {self.runtime.precision}, "
            f"out={self.runtime.out_dir}",
        ]
        return "\n".join(lines)


def _load_yaml_chain(path: Path, _seen: Optional[set] = None) -> dict:
    """Recursively resolve `_base_` merges; later files override earlier ones."""
    path = path.resolve()
    seen = _seen or set()
    if path in seen:
        raise ValueError(f"cyclic config _base_ involving {path}")
    seen.add(path)
    raw = yaml.safe_load(path.read_text()) or {}
    base_name = raw.pop("_base_", None)
    if not base_name:
        return raw
    base = _load_yaml_chain(path.parent / base_name, seen)
    return _deep_merge(base, raw)

# ------------------------------------------------------------------------- dataclass helpers

def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


_HINT_CACHE: dict[type, dict[str, Any]] = {}


def _hints(cls: type) -> dict[str, Any]:
    """
    Real field types for a dataclass.

    `dataclasses.fields(cls)[i].type` is only a *string* under
    `from __future__ import annotations`, which every module here uses, so comparing it to
    `float` silently never matches. get_type_hints resolves it against the defining module.
    """
    if cls not in _HINT_CACHE:
        _HINT_CACHE[cls] = get_type_hints(cls)
    return _HINT_CACHE[cls]


def _unwrap_optional(ann: Any) -> Any:
    args = [a for a in get_args(ann) if a is not type(None)]
    return args[0] if get_origin(ann) is Union and len(args) == 1 else ann


def _coerce(value: Any, annotation: Any) -> Any:
    """
    Coerce a YAML scalar or list to the annotated type.

    Scalars need this because PyYAML implements YAML 1.1, whose float resolver requires a
    signed exponent: `1.5e+6` parses as a float but `1.5e6` silently becomes the *string*
    "1.5e6", which then blows up somewhere far from the config file. Sequences need it
    because YAML has no tuple type.
    """
    if value is None:
        return None
    ann = _unwrap_optional(annotation)
    origin = get_origin(ann)
    if ann is float:
        return float(value)
    if ann is int and not isinstance(value, bool):
        return int(value)
    if ann is bool:
        return bool(value)
    if ann is str:
        return str(value)
    if origin in (tuple, abc.Sequence) and isinstance(value, (list, tuple)):
        return tuple(value)
    if origin is list and isinstance(value, (list, tuple)):
        return list(value)
    return value


def _build(cls: type, d: dict) -> Any:
    if not is_dataclass(cls):
        return d
    known = {f.name for f in fields(cls)}
    unknown = set(d) - known
    if unknown:
        raise KeyError(f"unknown key(s) for {cls.__name__}: {sorted(unknown)}")
    hints = _hints(cls)
    kwargs = {}
    for name in known:
        if name not in d:
            continue
        value, ann = d[name], hints[name]
        if is_dataclass(ann) and isinstance(value, dict):
            kwargs[name] = _build(ann, value)
        else:
            kwargs[name] = _coerce(value, ann)
    return cls(**kwargs)
