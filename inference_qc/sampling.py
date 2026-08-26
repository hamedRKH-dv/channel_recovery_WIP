"""Hardware keep-mask rules (embedded; no external yaml)."""

from __future__ import annotations

import numpy as np

_TASKS = {
    "rx64_to_128": {"n_channels": 128, "keep_count": 64, "rule": "n % 2 == 0"},
    "rx96a_to_128": {"n_channels": 128, "keep_count": 96, "rule": "n % 4 != 3"},
    "rx96b_to_128": {"n_channels": 128, "keep_count": 96, "rule": "n % 4 != 1"},
    "rx128_to_256": {"n_channels": 256, "keep_count": 128, "rule": "n % 2 == 0"},
}

DENSIFY_TASKS = frozenset({"rx128_to_256"})
RECOVERY_TASKS = frozenset({"rx64_to_128", "rx96a_to_128", "rx96b_to_128"})


def task_kind(task_id: str) -> str:
    if task_id in DENSIFY_TASKS:
        return "densify"
    if task_id in RECOVERY_TASKS:
        return "recovery"
    raise KeyError(f"Unknown task_id={task_id!r}")


def keep_indices(task_id: str, n_channels: int | None = None) -> np.ndarray:
    if task_id not in _TASKS:
        raise KeyError(f"Unknown task_id={task_id!r}")
    spec = _TASKS[task_id]
    n = int(spec.get("n_channels", n_channels or 128))
    rule = spec["rule"]
    keep = [n for n in range(n) if eval(rule, {"n": n, "True": True})]  # noqa: S307
    arr = np.asarray(keep, dtype=np.int64)
    expected = int(spec["keep_count"])
    if arr.size != expected:
        raise ValueError(f"{task_id}: expected {expected} keep, got {arr.size}")
    return arr


def binary_mask(task_id: str) -> np.ndarray:
    spec = _TASKS[task_id]
    n = int(spec["n_channels"])
    mask = np.zeros(n, dtype=np.float32)
    mask[keep_indices(task_id, n)] = 1.0
    return mask
