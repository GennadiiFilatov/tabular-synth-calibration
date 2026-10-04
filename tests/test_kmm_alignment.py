import os
from pathlib import Path
import re
import subprocess
import sys

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synth_validation.family_composition import _MODEL_LOSS_BASED_METHODS
from synth_validation.calibrator import (
    KMMAlignmentCalibrator,
    KMMAlignmentConfig,
    KernelTerms,
    PreparedData,
    build_kernel_terms,
    prepare_data,
    solve_kmm_alignment,
)
import synth_validation.calibrator as km
from synth_validation.runner import ExperimentRunner


class _Shift:
    def __init__(self, scale):
        self.scale = scale

    def predict(self, X):
        return np.asarray(X.iloc[:, 0]) * self.scale


MODELS = [_Shift(0.2), _Shift(0.5), _Shift(0.9)]


def _toy(n=20, n_real=15, seed=0):
    rng = np.random.default_rng(seed)
    X_synth = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"])
    y_synth = pd.Series(0.5 * X_synth["a"] + rng.normal(scale=0.1, size=n))
    X_real = pd.DataFrame(rng.normal(loc=0.3, size=(n_real, 2)), columns=["a", "b"])
    y_real = pd.Series(0.6 * X_real["a"] + rng.normal(scale=0.1, size=n_real))
    return X_synth, y_synth, X_real, y_real


def _fit(variant="sum", seed=0, **config):
    X_synth, y_synth, X_real, y_real = _toy(seed=seed)
    calibrator = KMMAlignmentCalibrator(variant, config, task_type="regression", loss_type="mae")
    calibrator.fit(MODELS, X_synth, y_synth, X_real, y_real)
    return calibrator, (X_synth, y_synth, X_real, y_real)


def _simplex_min(objective, n):
    result = minimize(
        objective, np.full(n, 1.0 / n), method="SLSQP", bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        options={"maxiter": 1000, "ftol": 1e-13},
    )
    return result.fun


def _objective(calibrator, data, alpha_x=0.0, alpha_y=0.0, alpha_z=0.0, rho=0.0, lam=0.0):
    terms = build_kernel_terms(calibrator.config, calibrator.variant, data, "regression")
    L, r = calibrator.loss_matrix, calibrator.real_losses
    n = len(L)
    u = np.full(n, 1.0 / n)
    alphas = {"x": alpha_x, "y": alpha_y, "z": alpha_z}

    def objective(w):
        total = rho * np.sum((r - L.T @ w) ** 2) + lam * np.sum((w - u) ** 2)
        for name, (K, kappa) in terms.blocks.items():
            total += alphas[name] * (w @ K @ w - 2.0 * kappa @ w)
        return total

    return objective


@pytest.mark.parametrize("variant", ["sum", "joint"])
def test_weights_lie_on_the_simplex(variant):
    calibrator, _ = _fit(variant)
    w = calibrator.weights
    assert w.shape == (20,)
    assert w.min() >= -1e-9 and abs(w.sum() - 1.0) < 1e-6


def test_make_psd_clips_indefinite_matrices_and_leaves_psd_alone():
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    fixed, clipped = km._make_psd(indefinite)
    assert clipped and np.linalg.eigvalsh(fixed).min() >= -1e-12
    psd = np.array([[2.0, 0.5], [0.5, 1.0]])
    unchanged, clipped = km._make_psd(psd)
    assert not clipped and np.allclose(unchanged, psd)


def test_alignment_only_limit_matches_independent_solution():
    config = dict(alpha_x=0.0, alpha_y=0.0, rho=1.0, lam_uniform=0.0)
    calibrator, data = _fit("sum", **config)
    L, r = calibrator.loss_matrix, calibrator.real_losses
    expected = _simplex_min(lambda w: np.sum((r - L.T @ w) ** 2), len(L))
    achieved = np.sum((r - L.T @ calibrator.weights) ** 2)
    assert achieved <= expected + 1e-7


def test_kmm_only_limit_matches_independent_solution_on_simplex():
    config = dict(alpha_x=1.0, alpha_y=0.0, rho=0.0, lam_uniform=0.0)
    calibrator, (X_synth, y_synth, X_real, y_real) = _fit("sum", **config)
    data = prepare_data(X_synth, y_synth, X_real, y_real, "regression")
    objective = _objective(calibrator, data, alpha_x=1.0)
    assert objective(calibrator.weights) <= _simplex_min(objective, 20) + 1e-7


def test_large_uniform_penalty_recovers_uniform_weights():
    calibrator, _ = _fit("sum", lam_uniform=1e6)
    np.testing.assert_allclose(calibrator.weights, np.full(20, 0.05), atol=1e-3)


@pytest.mark.parametrize("variant,alphas", [("sum", dict(alpha_x=0.7, alpha_y=0.4)), ("joint", dict(alpha_z=0.9))])
def test_full_problem_matches_independent_small_solution(variant, alphas):
    config = dict(rho=2.0, lam_uniform=0.05, **alphas)
    calibrator, (X_synth, y_synth, X_real, y_real) = _fit(variant, **config)
    data = prepare_data(X_synth, y_synth, X_real, y_real, "regression")
    objective = _objective(
        calibrator, data, rho=2.0, lam=0.05,
        alpha_x=alphas.get("alpha_x", 0.0), alpha_y=alphas.get("alpha_y", 0.0), alpha_z=alphas.get("alpha_z", 0.0),
    )
    assert objective(calibrator.weights) <= _simplex_min(objective, 20) + 1e-7


def test_brute_force_on_three_samples():
    rng = np.random.default_rng(3)
    X_synth = pd.DataFrame(rng.normal(size=(3, 2)), columns=["a", "b"])
    y_synth = pd.Series(rng.normal(size=3))
    X_real = pd.DataFrame(rng.normal(size=(5, 2)), columns=["a", "b"])
    y_real = pd.Series(rng.normal(size=5))
    calibrator = KMMAlignmentCalibrator(
        "sum", dict(alpha_x=1.0, alpha_y=0.0, rho=1.0, lam_uniform=0.1), task_type="regression", loss_type="mae"
    )
    calibrator.fit(MODELS[:2], X_synth, y_synth, X_real, y_real)
    data = prepare_data(X_synth, y_synth, X_real, y_real, "regression")
    objective = _objective(calibrator, data, alpha_x=1.0, rho=1.0, lam=0.1)

    grid = np.linspace(0.0, 1.0, 101)
    best = min(
        objective(np.array([a, b, 1.0 - a - b]))
        for a in grid for b in grid if a + b <= 1.0 + 1e-12
    )
    assert objective(calibrator.weights) <= best + 1e-6


def test_kappa_is_the_mean_kernel_to_the_real_holdout_on_a_toy_example():
    data = PreparedData(
        xs=np.array([[1.0], [2.0]]), xr=np.array([[1.0], [3.0], [5.0]]),
        ys=np.zeros((2, 1)), yr=np.zeros((3, 1)), n_classes=None,
    )
    config = KMMAlignmentConfig(alpha_x=1.0, alpha_y=0.0, kernel_x="linear")
    terms = build_kernel_terms(config, "sum", data, "regression")
    K, kappa = terms.blocks["x"]
    np.testing.assert_allclose(K, [[1.0, 2.0], [2.0, 4.0]])
    np.testing.assert_allclose(kappa, [3.0, 6.0])


def test_sum_without_y_and_rho_equals_joint_with_constant_y_kernel():
    sum_cal, _ = _fit("sum", alpha_x=1.0, alpha_y=0.0, rho=0.0, lam_uniform=0.1, bandwidth_x=1.0)
    joint_cal, _ = _fit(
        "joint", alpha_z=1.0, rho=0.0, lam_uniform=0.1, bandwidth_x=1.0,
        kernel_y="constant", joint_kernel="product",
    )
    np.testing.assert_allclose(sum_cal.weights, joint_cal.weights, atol=1e-6)


def test_concat_joint_kernel_runs_with_y_scale():
    calibrator, _ = _fit("joint", joint_kernel="concat", y_scale=2.0)
    assert abs(calibrator.weights.sum() - 1.0) < 1e-6


def test_classification_uses_delta_kernel_for_y():
    rng = np.random.default_rng(1)
    X_synth = pd.DataFrame(rng.normal(size=(12, 2)))
    y_synth = pd.Series(rng.integers(0, 2, size=12))
    X_real = pd.DataFrame(rng.normal(size=(9, 2)))
    y_real = pd.Series(rng.integers(0, 2, size=9))
    data = prepare_data(X_synth, y_synth, X_real, y_real, "classification")
    for variant, extra in (("sum", {}), ("joint", {}), ("joint", {"joint_kernel": "concat"})):
        terms = build_kernel_terms(KMMAlignmentConfig(**extra), variant, data, "classification")
        K, _ = terms.blocks["y" if variant == "sum" else "z"]
        assert np.linalg.eigvalsh(K).min() >= -1e-8
    assert build_kernel_terms(KMMAlignmentConfig(), "sum", data, "classification").info["kernel_y"] == "delta"


def test_fit_is_deterministic():
    first, _ = _fit("sum")
    second, _ = _fit("sum")
    np.testing.assert_array_equal(first.weights, second.weights)


def test_single_weight_vector_is_used_for_every_model():
    calibrator, (X_synth, y_synth, _, _) = _fit("sum")
    for model in MODELS:
        losses = np.abs(model.predict(X_synth) - np.asarray(y_synth))
        assert calibrator.evaluate_calibrated_loss(model, X_synth, y_synth) == pytest.approx(losses @ calibrator.weights)


def test_free_gamma_is_invariant_to_the_scale_of_r_but_none_is_not():
    rng = np.random.default_rng(5)
    L = rng.uniform(0.0, 2.0, size=(15, 4))
    r = L.mean(axis=0) + rng.normal(scale=0.2, size=4)
    X = pd.DataFrame(rng.normal(size=(15, 2)))
    y = pd.Series(rng.normal(size=15))

    def weights(align_scale, scale):
        calibrator = KMMAlignmentCalibrator(
            "sum", dict(alpha_x=0.0, alpha_y=0.0, rho=1.0, lam_uniform=1e-3, align_scale=align_scale),
            task_type="regression", loss_type="mae",
        )
        calibrator.fit_arrays(L, scale * r, X, y, X, y)
        return calibrator.weights

    np.testing.assert_allclose(weights("free_gamma", 1.0), weights("free_gamma", 3.0), atol=1e-4)
    assert np.abs(weights("none", 1.0) - weights("none", 3.0)).max() > 1e-3


def test_normalize_terms_still_returns_a_simplex_point():
    calibrator, _ = _fit("sum", normalize_terms=True)
    assert abs(calibrator.weights.sum() - 1.0) < 1e-6 and calibrator.weights.min() >= -1e-9


def test_diagnostics_report_terms_solver_and_holdout_flag():
    calibrator, _ = _fit("sum")
    d = calibrator.diagnostics_
    assert d["solver"] == "CLARABEL" and d["solver_status"] in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
    assert d["generator_saw_calibration_holdout"] is True
    assert {"mmd_x", "mmd_y", "align", "uniform", "total"} <= set(d["terms_before"])
    assert d["terms_after"]["total"] <= d["terms_before"]["total"] + 1e-9
    assert d["ess"] == pytest.approx(1.0 / np.sum(calibrator.weights ** 2))
    assert 0.0 < d["top1pct_mass"] <= 1.0


def test_solver_failure_raises(monkeypatch):
    monkeypatch.setattr(cp.Problem, "solve", lambda self, *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="CLARABEL"):
        _fit("sum")


def test_invalid_configuration_raises():
    with pytest.raises(ValueError):
        KMMAlignmentConfig(alpha_x=-1.0)
    with pytest.raises(ValueError):
        KMMAlignmentConfig(align_scale="other")
    with pytest.raises(ValueError):
        KMMAlignmentConfig.from_mapping({"nonexistent": 1})
    with pytest.raises(ValueError):
        KMMAlignmentCalibrator("other")


def test_methods_are_registered_in_runner_and_family_experiments():
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner._calibrator_registry = {}
    runner.verbose = False
    runner.task_type = "regression"
    runner.loss_type = "mae"
    runner.kmm_alignment_config = {"rho": 2.0}
    registry = runner._init_calibration_registry(["kmm_alignment_sum", "kmm_alignment_joint"])

    assert registry["kmm_alignment_sum"].variant == "sum"
    assert registry["kmm_alignment_joint"].variant == "joint"
    assert registry["kmm_alignment_sum"].config.rho == 2.0
    assert {"kmm_alignment_sum", "kmm_alignment_joint"} <= set(_MODEL_LOSS_BASED_METHODS)

    X_synth, y_synth, X_real, y_real = _toy()
    runner._fit_calibrator_for_method(
        "kmm_alignment_joint", registry["kmm_alignment_joint"],
        calibration_models=MODELS, X_synth=X_synth, y_synth=y_synth,
        X_real_val=X_real, y_real_val=y_real,
    )
    assert registry["kmm_alignment_joint"].fitted


def test_package_import_uses_calibrator_without_kmm_alignment_module():
    source_root = Path(__file__).resolve().parents[1] / "src"
    package_root = source_root / "synth_validation"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source_root)
    code = (
        "import sys, synth_validation; "
        "from synth_validation.calibrator import KMMAlignmentCalibrator, KMMAlignmentConfig; "
        "assert KMMAlignmentCalibrator and KMMAlignmentConfig; "
        "assert 'synth_validation.kmm_alignment' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=source_root.parent,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    old_module_import = re.compile(
        r"^\s*(?:from\s+(?:\.kmm_alignment|synth_validation\.kmm_alignment)\s+import"
        r"|import\s+synth_validation\.kmm_alignment)",
        re.MULTILINE,
    )
    for source_file in package_root.glob("*.py"):
        assert not old_module_import.search(source_file.read_text(encoding="utf-8")), source_file
