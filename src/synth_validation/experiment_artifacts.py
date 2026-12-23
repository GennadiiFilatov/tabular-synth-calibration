"""Atomic result persistence, resume integrity, and attempt history support."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


SCHEMA_VERSION = 2
RESULT_KEY_FIELDS = (
    "dataset",
    "generator",
    "seed",
    "fold",
    "regime",
    "composition_name",
    "calibration_method",
    "M_calibration",
    "synth_size_multiplier",
    "kmm_alignment_config",
)
_POOL_COLUMNS = (
    "dataset", "generator", "seed", "fold", "regime", "M_calibration",
    "calibration_method", "h_eval_ids", "h_cal_ids", "eval_pool_seed",
    "cal_seed", "pool_seed", "architecture_universe_seed",
    "calibration_split_seed", "cv_seed", "global_random_seed",
    "generator_saw_calibration_holdout",
)


class ArtifactIntegrityError(ValueError):
    """Raised when persisted artifact files are missing, mismatched, or incompatible."""


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.ndarray, tuple, set)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float):
        if np.isnan(value):
            return None
        if not np.isfinite(value):
            return None
    if pd.isna(value):
        return None
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")


def _strict_json_load(path: Path) -> dict[str, Any]:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"Invalid JSON constant '{token}' in {path.name}.")
            ),
        )
    except json.JSONDecodeError as exc:
        raise ArtifactIntegrityError(f"Invalid JSON in sidecar {path}: {exc}") from exc


def _normalize_json_value(value: Any, *, allow_missing: bool = True) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, tuple):
        value = list(value)
    elif isinstance(value, set):
        value = sorted(list(value))
    elif isinstance(value, Path):
        value = str(value)
    elif isinstance(value, pd.Timestamp):
        value = value.isoformat()

    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key in sorted(value.keys(), key=lambda x: str(x)):
            normalized[str(key)] = _normalize_json_value(value[key], allow_missing=allow_missing)
        return normalized
    if isinstance(value, list):
        return [_normalize_json_value(item, allow_missing=allow_missing) for item in value]
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
    if value is pd.NA or value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value
    if not allow_missing:
        raise TypeError(f"Unsupported JSON value type: {type(value).__name__}")
    return _json_default(value)


def _canonical_json(value: Any) -> str:
    normalized = _normalize_json_value(value, allow_missing=False)
    return json.dumps(
        normalized,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _normalized_config(
    config: Mapping[str, Any], diabetes_zero_as_missing: Optional[bool]
) -> dict[str, Any]:
    normalized = dict(config)
    if diabetes_zero_as_missing is not None:
        normalized["diabetes_zero_as_missing"] = bool(diabetes_zero_as_missing)
    else:
        normalized.setdefault("diabetes_zero_as_missing", False)
    return _normalize_json_value(normalized, allow_missing=False)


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


def _parse_maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return None
    if not ((stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]"))):
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def _normalize_key_value(value: Any) -> Any:
    value = _parse_maybe_json(value)
    return _normalize_json_value(value, allow_missing=False)


def _result_identity_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    seed = row.get("seed", row.get("global_random_seed", row.get("cv_seed")))
    method = row.get("calibration_method", row.get("method"))
    kmm_config = row.get("kmm_alignment_config", row.get("kmm_config"))
    payload = {
        "dataset": _normalize_key_value(row.get("dataset")),
        "generator": _normalize_key_value(row.get("generator")),
        "seed": _normalize_key_value(seed),
        "fold": _normalize_key_value(row.get("fold")),
        "regime": _normalize_key_value(row.get("regime")),
        "composition_name": _normalize_key_value(row.get("composition_name")),
        "calibration_method": _normalize_key_value(method),
        "M_calibration": _normalize_key_value(row.get("M_calibration")),
        "synth_size_multiplier": _normalize_key_value(row.get("synth_size_multiplier")),
        "kmm_alignment_config": _normalize_key_value(kmm_config),
    }
    return payload


def build_result_id(row: Mapping[str, Any]) -> str:
    payload = _result_identity_payload(row)
    canonical = _canonical_json(payload)
    return sha256(canonical.encode("utf-8")).hexdigest()


def _record_success(record: Mapping[str, Any]) -> bool:
    if str(record.get("regime", "")).strip() == "__error__":
        return False
    if str(record.get("composition_name", "")).strip() == "__error__":
        return False
    error_value = record.get("error")
    if error_value is not None and str(error_value).strip():
        return False
    status = str(record.get("attempt_status", "success")).strip().lower()
    return status in {"", "success"}


def _stamp_attempt_metadata(record: Mapping[str, Any], *, status: str, attempt_index: int) -> dict[str, Any]:
    stamped = dict(record)
    stamped["attempt_status"] = status
    stamped["attempt_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    stamped["attempt_id"] = f"{record['result_id']}-attempt-{attempt_index:06d}"
    return stamped


def _csv_ready(results: pd.DataFrame) -> pd.DataFrame:
    serialized = results.copy()
    for column in serialized.columns:
        if serialized[column].map(
            lambda value: isinstance(value, (list, tuple, set, dict, np.ndarray))
        ).any():
            serialized[column] = serialized[column].map(
                lambda value: json.dumps(
                    _normalize_json_value(value, allow_missing=False),
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                )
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


def _artifact_paths(results_dir: Path, stem: str) -> dict[str, Path]:
    return {
        "csv_path": results_dir / f"{stem}.csv",
        "sidecar_path": results_dir / f"{stem}.json",
        "attempts_csv_path": results_dir / f"{stem}.attempts.csv",
    }


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_state(
    *,
    paths: Mapping[str, Path],
    config_data: Mapping[str, Any],
    config_hash: str,
    resume: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    csv_exists = paths["csv_path"].exists()
    sidecar_exists = paths["sidecar_path"].exists()
    attempts_exists = paths["attempts_csv_path"].exists()

    if not csv_exists and not sidecar_exists and not attempts_exists:
        return pd.DataFrame(), pd.DataFrame()
    if attempts_exists and (not csv_exists or not sidecar_exists):
        raise ArtifactIntegrityError(
            "Artifact files are inconsistent: attempts history exists without matching CSV+JSON artifacts."
        )
    if not resume:
        raise ArtifactIntegrityError(
            "Artifact files already exist and resume=False. Use a new stem to avoid overwriting prior artifacts."
        )
    if csv_exists != sidecar_exists:
        raise ArtifactIntegrityError(
            "Artifact files are inconsistent: both CSV and JSON sidecar must exist for resume."
        )

    sidecar = _strict_json_load(paths["sidecar_path"])
    schema_version = sidecar.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ArtifactIntegrityError(
            f"Unsupported artifact schema_version={schema_version!r}. "
            f"Expected schema_version={SCHEMA_VERSION}. Use a new stem or migrate manually."
        )
    if sidecar.get("csv_file") != paths["csv_path"].name:
        raise ArtifactIntegrityError(
            f"Artifact sidecar points to '{sidecar.get('csv_file')}', expected '{paths['csv_path'].name}'."
        )
    if sidecar.get("config_hash_sha256") != config_hash or sidecar.get("config") != config_data:
        raise ArtifactIntegrityError("Cannot resume artifacts with a different experiment configuration.")

    existing_results = pd.read_csv(paths["csv_path"])
    if "result_id" not in existing_results.columns:
        raise ArtifactIntegrityError(
            "Existing CSV does not contain result_id. Use a new stem or migrate old artifacts safely."
        )
    expected_hash = sidecar.get("csv_sha256")
    if expected_hash and _sha256_file(paths["csv_path"]) != expected_hash:
        raise ArtifactIntegrityError("CSV and sidecar checksum mismatch. Previous write likely failed mid-way.")
    expected_rows = sidecar.get("rows_written")
    if expected_rows is not None and int(expected_rows) != len(existing_results):
        raise ArtifactIntegrityError(
            f"CSV row count mismatch: sidecar has {expected_rows}, CSV has {len(existing_results)}."
        )

    if attempts_exists:
        attempts = pd.read_csv(paths["attempts_csv_path"])
    else:
        attempts = pd.DataFrame()
    return existing_results, attempts


def load_completed_result_ids(
    results_dir: Path | str,
    stem: str,
    config: Mapping[str, Any],
    *,
    diabetes_zero_as_missing: Optional[bool] = None,
) -> set[str]:
    """Load successfully persisted result IDs for idempotent resume planning."""
    if not stem or Path(stem).name != stem:
        raise ValueError("stem must be a non-empty filename stem without directories.")
    results_dir = Path(results_dir)
    paths = _artifact_paths(results_dir, stem)
    config_data = _normalized_config(config, diabetes_zero_as_missing)
    config_hash = sha256(_canonical_json(config_data).encode("utf-8")).hexdigest()
    existing_results, _ = _load_state(
        paths=paths,
        config_data=config_data,
        config_hash=config_hash,
        resume=True,
    )
    if existing_results.empty:
        return set()
    return set(existing_results["result_id"].astype(str))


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
    """Write strict JSON/CSV artifacts with idempotent success resume semantics."""
    if not stem or Path(stem).name != stem:
        raise ValueError("stem must be a non-empty filename stem without directories.")
    results_dir = Path(results_dir)
    paths = _artifact_paths(results_dir, stem)
    csv_path = paths["csv_path"]
    sidecar_path = paths["sidecar_path"]
    attempts_csv_path = paths["attempts_csv_path"]
    config_data = _normalized_config(config, diabetes_zero_as_missing)
    config_hash = sha256(_canonical_json(config_data).encode("utf-8")).hexdigest()

    existing_results, existing_attempts = _load_state(
        paths=paths,
        config_data=config_data,
        config_hash=config_hash,
        resume=resume,
    )

    incoming_records = []
    for row in results.to_dict(orient="records"):
        normalized_record = _normalize_json_value(row, allow_missing=False)
        computed_result_id = build_result_id(normalized_record)
        result_id = normalized_record.get("result_id")
        if result_id is not None and str(result_id).strip() and str(result_id) != computed_result_id:
            raise ValueError("Incoming row contains result_id incompatible with its identity key fields.")
        normalized_record["result_id"] = computed_result_id
        normalized_record["result_identity"] = _result_identity_payload(normalized_record)
        incoming_records.append(normalized_record)

    merged_results_by_id = {}
    for row in existing_results.to_dict(orient="records"):
        result_id = str(row["result_id"])
        merged_results_by_id[result_id] = row

    attempts_records = existing_attempts.to_dict(orient="records") if not existing_attempts.empty else []
    attempt_index = len(attempts_records) + 1
    for row in incoming_records:
        status = "success" if _record_success(row) else "error"
        attempts_records.append(_stamp_attempt_metadata(row, status=status, attempt_index=attempt_index))
        attempt_index += 1
        if status == "success":
            merged_results_by_id[row["result_id"]] = row

    merged_records = [merged_results_by_id[key] for key in sorted(merged_results_by_id)]
    merged = pd.DataFrame(merged_records)
    attempts_df = pd.DataFrame(attempts_records)

    repo_path = Path(repo_root) if repo_root is not None else Path.cwd()
    records = merged.to_dict(orient="records")
    seed_columns = [
        column for column in merged.columns
        if column == "seed" or column.endswith("_seed") or column.endswith("_seeds")
    ]
    pool_columns = [column for column in _POOL_COLUMNS if column in merged.columns]
    sidecar_data = {
        "schema_version": SCHEMA_VERSION,
        "config": config_data,
        "config_hash_sha256": config_hash,
        "result_key_fields": list(RESULT_KEY_FIELDS),
        "git": _git_metadata(repo_path),
        "results": records,
        "seeds": [
            {key: row.get(key) for key in seed_columns}
            for row in records
        ],
        "pools": [
            {key: row.get(key) for key in pool_columns}
            for row in records
        ],
        "csv_file": csv_path.name,
        "rows_written": len(merged),
        "attempts_csv_file": attempts_csv_path.name,
        "attempts_rows_written": len(attempts_df),
    }

    _atomic_write(csv_path, lambda stream: _csv_ready(merged).to_csv(stream, index=False))
    _atomic_write(
        attempts_csv_path,
        lambda stream: _csv_ready(attempts_df).to_csv(stream, index=False),
    )
    sidecar_data["csv_sha256"] = _sha256_file(csv_path)
    sidecar_data["attempts_csv_sha256"] = _sha256_file(attempts_csv_path)
    _atomic_write(
        sidecar_path,
        lambda stream: json.dump(
            _normalize_json_value(sidecar_data, allow_missing=False),
            stream,
            indent=2,
            default=_json_default,
            allow_nan=False,
            ensure_ascii=False,
        ),
    )
    return {
        "csv_path": csv_path,
        "sidecar_path": sidecar_path,
        "attempts_csv_path": attempts_csv_path,
        "results": merged,
        "attempts": attempts_df,
        "completed_result_ids": set(merged_results_by_id),
        "rows_written": len(merged),
    }