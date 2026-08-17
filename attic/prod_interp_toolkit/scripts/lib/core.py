"""Shared paths and CSV/YAML helpers for the deep-interpolation dataset factory."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = ROOT / "scripts"
LIB_ROOT = SCRIPTS_ROOT / "lib"
CONFIG_ROOT = SCRIPTS_ROOT / "configs"
DATA_ROOT = ROOT / "data"
REGISTRY_ROOT = DATA_ROOT / "registries"
MANIFEST_ROOT = DATA_ROOT / "manifests"
PROCESSED_ROOT = DATA_ROOT / "processed"
BASE_128_ROOT = PROCESSED_ROOT / "base_128"
RELEASE_ROOT = DATA_ROOT / "releases"
LOG_ROOT = DATA_ROOT / "logs"

PROFILES: tuple[str, str, str] = ("ZeroAngle", "NegAngle", "PosAngle")
PROFILE_TO_STUDENT: dict[str, str] = {
    "ZeroAngle": "zero_angle",
    "NegAngle": "steered",
    "PosAngle": "steered",
}

SUPERVISED_TASK_IDS: tuple[str, str, str] = (
    "rx64_to_128",
    "rx96a_to_128",
    "rx96b_to_128",
)


def ensure_layout() -> None:
    for path in (
        LIB_ROOT,
        CONFIG_ROOT,
        REGISTRY_ROOT,
        MANIFEST_ROOT,
        PROCESSED_ROOT,
        BASE_128_ROOT,
        RELEASE_ROOT,
        LOG_ROOT,
        MANIFEST_ROOT / "splits",
        MANIFEST_ROOT / "tasks",
        MANIFEST_ROOT / "dedup_reports",
    ):
        path.mkdir(parents=True, exist_ok=True)
    for task_id in SUPERVISED_TASK_IDS:
        (MANIFEST_ROOT / "tasks" / task_id).mkdir(parents=True, exist_ok=True)


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = CONFIG_ROOT / resolved
    with resolved.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    resolved = Path(path)
    if not resolved.is_file():
        return []
    with resolved.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(
    path: str | Path,
    rows: list[dict[str, str]],
    *,
    fieldnames: list[str] | tuple[str, ...] | None = None,
) -> None:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError("fieldnames required when writing zero rows")
        fieldnames = list(rows[0].keys())
    with resolved.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(rows: list[dict[str, str]], path: str | Path) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty manifest: {path}")
    write_csv_rows(path, rows)


def student_for_profile(profile: str) -> str:
    if profile not in PROFILE_TO_STUDENT:
        raise KeyError(f"Unknown profile {profile!r}")
    return PROFILE_TO_STUDENT[profile]


def clip_output_key(inspection_id: str, clip_id: str) -> str:
    return f"{inspection_id}_{clip_id}".replace("/", "_")


def load_release_config() -> dict[str, Any]:
    return load_yaml("release.yaml")
