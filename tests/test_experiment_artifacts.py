import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synth_validation.experiment_artifacts import write_experiment_artifacts


def _rows(folds=(1,)):
    return pd.DataFrame([
        {
            "dataset": "tiny",
            "generator": "ctgan",
            "seed": 17,
            "fold": fold,
            "regime": "random_mixed",
            "M_calibration": 5,
            "calibration_method": method,
            "h_eval_ids": [f"eval-{fold}-0", f"eval-{fold}-1"],
            "h_cal_ids": [f"cal-{fold}-0"],
            "eval_pool_seed": 3,
            "cal_seed": 4,
            "pool_seed": 4,
            "architecture_universe_seed": 42,
            "calibration_split_seed": 17 + fold,
            "cv_seed": 17,
            "global_random_seed": 42,
            "eval_training_seeds": {f"eval-{fold}-0": 100 + fold},
            "cal_training_seeds": {f"cal-{fold}-0": 200 + fold},
            "generator_saw_calibration_holdout": True,
        }
        for fold in folds
        for method in ("alignment", "density")
    ])


def test_artifacts_atomically_write_config_seeds_pool_ids_and_holdout_flag(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    result = write_experiment_artifacts(
        _rows(), tmp_path, "family-run", {"n_folds": 2}, repo_root=repo_root
    )

    assert result["csv_path"].exists()
    assert result["sidecar_path"].exists()
    assert result["rows_written"] == 2
    assert not list(tmp_path.glob("*.tmp"))

    saved = pd.read_csv(result["csv_path"])
    assert set(saved["calibration_method"]) == {"alignment", "density"}
    sidecar = json.loads(result["sidecar_path"].read_text(encoding="utf-8"))
    assert sidecar["config"]["diabetes_zero_as_missing"] is False
    assert sidecar["config"]["n_folds"] == 2
    expected_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True,
        check=True, text=True,
    ).stdout.strip()
    assert sidecar["git"]["commit"] == expected_commit
    assert isinstance(sidecar["git"]["dirty"], bool)
    assert len(sidecar["seeds"]) == 2
    assert sidecar["seeds"][0]["eval_training_seeds"]
    assert sidecar["pools"][0]["h_eval_ids"] == ["eval-1-0", "eval-1-1"]
    assert sidecar["pools"][0]["h_cal_ids"] == ["cal-1-0"]
    assert sidecar["pools"][0]["generator_saw_calibration_holdout"] is True


def test_resume_appends_only_new_method_fold_keys(tmp_path):
    first = write_experiment_artifacts(
        _rows((1,)), tmp_path, "family-run", {"n_folds": 2}, repo_root=tmp_path
    )
    resumed = write_experiment_artifacts(
        _rows((1, 2)), tmp_path, "family-run", {"n_folds": 2}, repo_root=tmp_path
    )

    assert first["rows_written"] == 2
    assert resumed["rows_written"] == 4
    saved = pd.read_csv(resumed["csv_path"])
    assert len(saved) == 4
    assert not saved.duplicated(
        ["dataset", "generator", "seed", "fold", "regime", "M_calibration", "calibration_method"]
    ).any()


def test_resume_rejects_a_different_configuration(tmp_path):
    write_experiment_artifacts(
        _rows((1,)), tmp_path, "family-run", {"n_folds": 2}, repo_root=tmp_path
    )
    with pytest.raises(ValueError, match="different experiment configuration"):
        write_experiment_artifacts(
            _rows((2,)), tmp_path, "family-run", {"n_folds": 3}, repo_root=tmp_path
        )
