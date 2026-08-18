"""Seeding, devices, EMA, metric meters and run logging."""

from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def autocast_dtype(precision: str) -> Optional[torch.dtype]:
    return {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


class AverageMeter:
    def __init__(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


class MetricTracker:
    """Running means for a dict of scalars, reset each logging interval."""

    def __init__(self) -> None:
        self.meters: dict[str, AverageMeter] = {}

    def update(self, values: dict[str, float], n: int = 1) -> None:
        for k, v in values.items():
            self.meters.setdefault(k, AverageMeter()).update(float(v), n)

    def averages(self) -> dict[str, float]:
        return {k: m.avg for k, m in self.meters.items()}

    def reset(self) -> None:
        self.meters.clear()


class ModelEMA:
    """
    Exponential moving average of the network weights, used for validation.

    The whole mask layer is excluded on purpose. The layout is a discrete top-k of the logits,
    so an averaged logit vector can select a *different* layout than the one the network was
    trained against, and the EMA evaluation would then measure a model/mask pair that never
    existed. Its `frozen_mask` buffer also changes shape when the layout is pinned, which an
    averaged copy cannot follow.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999,
                 exclude_prefixes: Iterable[str] = ("mask_layer.",)):
        self.decay = decay
        self.exclude_prefixes = tuple(exclude_prefixes)
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()
                       if self._tracked(k, v)}

    def _tracked(self, key: str, value: torch.Tensor) -> bool:
        return (value.dtype.is_floating_point
                and not key.startswith(self.exclude_prefixes))

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            shadow = self.shadow.get(k)
            if shadow is not None and shadow.shape == v.shape:
                shadow.mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd: dict) -> None:
        self.decay = sd["decay"]
        self.shadow = {k: v.clone() for k, v in sd["shadow"].items()}

    class _Swap:
        def __init__(self, ema: "ModelEMA", model: torch.nn.Module):
            self.ema, self.model, self.backup = ema, model, {}

        def __enter__(self):
            sd = self.model.state_dict()
            for k, v in self.ema.shadow.items():
                self.backup[k] = sd[k].detach().clone()
                sd[k].copy_(v.to(sd[k].dtype))
            return self.model

        def __exit__(self, *exc):
            sd = self.model.state_dict()
            for k, v in self.backup.items():
                sd[k].copy_(v)
            self.backup.clear()
            return False

    def applied_to(self, model: torch.nn.Module) -> "ModelEMA._Swap":
        """`with ema.applied_to(model):` evaluates with averaged weights, then restores."""
        return ModelEMA._Swap(self, model)


def _redirect_netrc_if_broken() -> Optional[str]:
    """If ``~/.netrc`` is a directory, point ``NETRC`` at a real file wandb can write."""
    broken = Path.home() / ".netrc"
    if not broken.is_dir():
        return None
    alt = Path.home() / ".config" / "wandb" / "netrc"
    alt.parent.mkdir(parents=True, exist_ok=True)
    if not alt.exists():
        alt.touch(mode=0o600)
    os.environ["NETRC"] = str(alt)
    return str(alt)


def _wandb_login_hint(netrc_path: Optional[str]) -> str:
    if netrc_path:
        return (f"~/.netrc is a directory. Run:  export NETRC={netrc_path} && wandb login"
                "  (or set WANDB_API_KEY). CSV/JSONL only until then.")
    return "Run `wandb login` or set WANDB_API_KEY. CSV/JSONL only until then."


class RunLogger:
    """
    Console + CSV + JSONL. TensorBoard / W&B are optional extras (soft imports).
    """

    def __init__(self, out_dir: str | Path, use_tensorboard: bool = False,
                 wandb_cfg: Optional[dict[str, Any]] = None,
                 config: Optional[dict[str, Any]] = None):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = (self.dir / "log.jsonl").open("a")
        self._csv_file = None
        self._csv = None
        self.tb = None
        self.wandb = None
        self.wandb_url: Optional[str] = None
        # ponytail: wandb.log at the same step overwrites prior keys (channel
        # panel vanished when bmode / val scalars logged separately). Merge
        # until the step changes. Upgrade: wandb's explicit commit API.
        self._wb_step: Optional[int] = None
        self._wb_payload: dict[str, Any] = {}
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(self.dir / "tb"))
            except Exception as exc:                     # noqa: BLE001
                print(f"tensorboard unavailable ({exc}); logging to CSV/JSONL only")
        if wandb_cfg:
            self._init_wandb(wandb_cfg, config or {})

    def _init_wandb(self, wandb_cfg: dict[str, Any], config: dict[str, Any]) -> None:
        # Keep W&B's on-disk run dir under out_dir. A bare ./wandb/ in the project root
        # shadows the real package once scripts/_bootstrap puts ROOT on sys.path.
        os.environ.setdefault("WANDB_DIR", str(self.dir))
        netrc_hint = _redirect_netrc_if_broken()
        try:
            import wandb
        except ImportError as exc:
            print(f"wandb unavailable ({exc}); install with: pip install wandb")
            return
        if not hasattr(wandb, "init"):
            shadowed = getattr(wandb, "__path__", [getattr(wandb, "__file__", "?")])
            raise ImportError(
                f"import wandb resolved to {list(shadowed)} which is not the Weights & Biases "
                f"package (no .init). Delete/rename that local wandb/ folder and retry."
            )
        # ~/.netrc is a directory on this machine; wandb.login would prompt then crash.
        # timeout=0: use existing creds (WANDB_API_KEY or NETRC file), never prompt.
        try:
            logged_in = bool(os.environ.get("WANDB_API_KEY")) or bool(
                wandb.login(timeout=0, verify=False))
        except Exception as exc:                         # noqa: BLE001
            print(f"wandb login failed ({exc}); {_wandb_login_hint(netrc_hint)}")
            return
        if not logged_in:
            print(f"Not logged in to W&B. {_wandb_login_hint(netrc_hint)}")
            return
        try:
            run = wandb.init(
                project=wandb_cfg.get("project") or "chanrec",
                entity=wandb_cfg.get("entity") or None,
                name=wandb_cfg.get("name") or self.dir.name,
                dir=str(self.dir),
                config=config,
                resume="allow",
            )
        except Exception as exc:                         # noqa: BLE001
            print(f"wandb init failed ({exc}); logging to CSV/JSONL only")
            return
        self.wandb = wandb
        self.wandb_url = getattr(run, "url", None) or getattr(run, "get_url", lambda: None)()
        if self.wandb_url:
            print(f"W&B: {self.wandb_url}")

    def _wb_flush(self) -> None:
        if self.wandb is None or self._wb_step is None or not self._wb_payload:
            return
        self.wandb.log(self._wb_payload, step=self._wb_step)
        self._wb_payload = {}

    def _wb_put(self, step: int, payload: dict[str, Any]) -> None:
        if self.wandb is None:
            return
        if self._wb_step is not None and step != self._wb_step:
            self._wb_flush()
        self._wb_step = step
        self._wb_payload.update(payload)

    def log_image(self, step: int, key: str, image: Any) -> Optional[Path]:
        """Save a PNG under ``viz/`` and queue it for the W&B commit of ``step``."""
        viz_dir = self.dir / "viz"
        viz_dir.mkdir(parents=True, exist_ok=True)
        safe = key.replace("/", "_")
        path = viz_dir / f"{safe}_step{step:06d}.png"
        image.save(path)
        if self.wandb is not None:
            self._wb_put(step, {key: self.wandb.Image(str(path))})
        return path

    def log(self, step: int, split: str, values: dict[str, Any]) -> None:
        row = {"step": step, "split": split, "time": time.time(), **values}
        self.jsonl.write(json.dumps(row) + "\n")
        self.jsonl.flush()
        if self._csv is None:
            self._csv_file = (self.dir / "log.csv").open("a", newline="")
            self._csv = csv.DictWriter(self._csv_file, fieldnames=list(row))
            if self._csv_file.tell() == 0:
                self._csv.writeheader()
        # A later row may carry keys the header lacks (val adds metrics train does not).
        self._csv.writerow({k: row.get(k) for k in self._csv.fieldnames})
        self._csv_file.flush()
        if self.tb is not None:
            for k, v in values.items():
                if isinstance(v, (int, float)):
                    self.tb.add_scalar(f"{split}/{k}", v, step)
        if self.wandb is not None:
            payload = {f"{split}/{k}": v for k, v in values.items()
                       if isinstance(v, (int, float))}
            payload["step"] = step
            self._wb_put(step, payload)
            if split == "val":
                self._wb_flush()

    def write_text(self, name: str, text: str) -> None:
        (self.dir / name).write_text(text)

    def write_json(self, name: str, obj: Any) -> None:
        (self.dir / name).write_text(json.dumps(obj, indent=2, default=str))

    def close(self) -> None:
        self._wb_flush()
        self.jsonl.close()
        if self._csv_file is not None:
            self._csv_file.close()
        if self.tb is not None:
            self.tb.close()
        if self.wandb is not None:
            self.wandb.finish()
            self.wandb = None


def format_scalars(d: dict[str, Any], precision: int = 4) -> str:
    parts = []
    for k, v in d.items():
        parts.append(f"{k}={v:.{precision}f}" if isinstance(v, float) else f"{k}={v}")
    return "  ".join(parts)


def human_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"
