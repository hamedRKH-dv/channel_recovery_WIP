"""Channel sampling patterns for supervised sparse→128 tasks."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from .core import CONFIG_ROOT, SUPERVISED_TASK_IDS, load_yaml


@lru_cache(maxsize=1)
def load_sampling_config() -> dict[str, Any]:
    return load_yaml(CONFIG_ROOT / "sampling_patterns.yaml")


def keep_indices_for_rule(n_channels: int, rule: str) -> np.ndarray:
    """Evaluate a simple boolean rule over channel index n."""
    keep: list[int] = []
    for n in range(n_channels):
        if eval(rule, {"__builtins__": {}}, {"n": n}):  # noqa: S307 — trusted config
            keep.append(n)
    return np.asarray(keep, dtype=np.int32)


def get_task_keep_indices(task_id: str) -> np.ndarray:
    cfg = load_sampling_config()
    n_channels = int(cfg.get("n_channels", 128))
    tasks = cfg.get("tasks", {})
    if task_id not in tasks:
        raise KeyError(f"Unknown task_id {task_id!r}; expected one of {list(tasks)}")
    rule = str(tasks[task_id]["rule"])
    keep = keep_indices_for_rule(n_channels, rule)
    expected = int(tasks[task_id].get("keep_count", len(keep)))
    if len(keep) != expected:
        raise ValueError(
            f"Task {task_id}: rule {rule!r} kept {len(keep)} channels, expected {expected}"
        )
    return keep


def get_task_mask(task_id: str, n_channels: int | None = None) -> np.ndarray:
    cfg = load_sampling_config()
    n = int(n_channels if n_channels is not None else cfg.get("n_channels", 128))
    mask = np.zeros(n, dtype=bool)
    keep = get_task_keep_indices(task_id)
    if keep.max() >= n:
        raise ValueError(f"Keep index {int(keep.max())} out of range for n_channels={n}")
    mask[keep] = True
    return mask


def apply_channel_mask(iq: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero dropped channels. iq shape (C, T) or (..., C, T)."""
    out = np.array(iq, copy=True)
    if out.ndim == 2:
        out[~mask, :] = 0
    elif out.ndim >= 3:
        out[..., ~mask, :] = 0
    else:
        raise ValueError(f"Unsupported iq ndim={out.ndim}")
    return out


def keep_indices_csv(task_id: str) -> str:
    return ",".join(str(int(i)) for i in get_task_keep_indices(task_id))


def validate_all_supervised_patterns() -> dict[str, int]:
    counts: dict[str, int] = {}
    for task_id in SUPERVISED_TASK_IDS:
        counts[task_id] = int(get_task_keep_indices(task_id).size)
    return counts
