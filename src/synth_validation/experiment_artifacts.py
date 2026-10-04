"""Atomic result persistence and fold-level resume support."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


_POOL_COLUMNS = (
    "dataset", "generator", "seed", "fold", "regime", "M_calibration",
    "calibration_method", "h_eval_ids", "h_cal_ids", "eval_pool_seed",
    "cal_seed", "pool_seed", "architecture_universe_seed",
    "calibration_split_seed", "cv_seed", "global_random_seed",
    "generator_saw_calibration_holdout",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.ndarray, tuple, set)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value):
        return None
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")


def _normalized_config(
    config: Mapping[str, Any], diabetes_zero_as_missing: Optional[bool]
) -> dict[str, Any]:
    normalized = dict(config)
    if diabetes_zero_as_missing is not None:
        normalized["diabetes_zero_as_missing"] = bool(diabetes_zero_as_missing)
    else:
        normalized.setdefault("diabetes_zero_as_missing", False)
    return json.loads(json.dumps(normalized, default=_json_default))


def _git_metadata(repo_root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_root, check=True,
            capture_output=True, text=True,
        ).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _resume_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    seed = row.get("seed", row.get("global_random_seed", row.get("cv_seed")))
    return (
        row.get("dataset"),
        row.get("generator"),
        seed,
        row.get("fold"),
        row.get("regime"),
        row.get("M_calibration"),
        row.get("calibration_method", row.get("method")),
    )


def _merge_resume_rows(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    records = existing.to_dict(orient="records") if not existing.empty else []
    seen = {_resume_key(row) for row in records}
    for row in incoming.to_dict(orient="records"):
        key = _resume_key(row)
        if key not in seen:
            records.append(row)
            seen.add(key)
    return pd.DataFrame(records, columns=list(dict.fromkeys([*existing.columns, *incoming.columns])))


def _csv_ready(results: pd.DataFrame) -> pd.DataFrame:
    serialized = results.copy()
    for column in serialized.columns:
        if serialized[column].map(
            lambda value: isinstance(value, (list, tuple, set, dict, np.ndarray))
        ).any():
            serialized[column] = serialized[column].map(
                lambda value: json.dumps(value, default=_json_default, sort_keys=True)
                if isinstance(value, (list, tuple, set, dict, np.ndarray)) else value
            )
    return serialized


def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def write_experiment_artifacts(
    results: pd.DataFrame,
    results_dir: Path | str,
    stem: str,
    config: Mapping[str, Any],
    *,
    resume: bool = True,
    diabetes_zero_as_missing: Optional[bool] = None,
    repo_root: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Write a tidy CSV and JSON sidecar, optionally appending unseen fold keys.

    Resume identity is dataset/generator/seed/fold/regime/M plus calibration
    method, so distinct methods in a shared fold never overwrite one another.
    """
    if not stem or Path(stem).name != stem:
        raise ValueError("stem must be a non-empty filename stem without directories.")
    results_dir = Path(results_dir)
    csv_path = results_dir / f"{stem}.csv"
    sidecar_path = results_dir / f"{stem}.json"
    config_data = _normalized_config(config, diabetes_zero_as_missing)

    merged = results.copy()
    if resume and csv_path.exists():
        existing = pd.read_csv(csv_path)
        if sidecar_path.exists():
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if sidecar.get("config") != config_data:
                raise ValueError("Cannot resume artifacts with a different experiment configuration.")
        merged = _merge_resume_rows(existing, merged)

    repo_path = Path(repo_root) if repo_root is not None else Path.cwd()
    records = merged.to_dict(orient="records")
    seed_columns = [
        column for column in merged.columns
        if column == "seed" or column.endswith("_seed") or column.endswith("_seeds")
    ]
    pool_columns = [column for column in _POOL_COLUMNS if column in merged.columns]
    sidecar_data = {
        "schema_version": 1,
        "config": config_data,
        "git": _git_metadata(repo_path),
        "seeds": [
            {key: row.get(key) for key in seed_columns}
            for row in records
        ],
        "pools": [
            {key: row.get(key) for key in pool_columns}
            for row in records
        ],
        "csv_file": csv_path.name,
    }

    _atomic_write(csv_path, lambda stream: _csv_ready(merged).to_csv(stream, index=False))
    _atomic_write(
        sidecar_path,
        lambda stream: json.dump(sidecar_data, stream, indent=2, default=_json_default),
    )
    return {
        "csv_path": csv_path,
        "sidecar_path": sidecar_path,
        "results": merged,
        "rows_written": len(merged),
    }