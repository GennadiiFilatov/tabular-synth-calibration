#!/usr/bin/env python
"""
Validation of family-composition/M_calibration-sweep pool validation.

Uses lightweight fake `ExperimentRunner`-like stubs (no GAN/model training) so
these checks run fast. End-to-end behavior against a real dataset/generator is
exercised in notebooks/family_dependency_experiment.ipynb instead.
"""

import os
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synth_validation.models import ModelConfig
from synth_validation.family_composition import (
    _validate_and_build_pool,
    default_family_compositions,
    run_family_composition_experiment,
    run_mcal_sweep_experiment,
)
from synth_validation.pooling import PoolConfig, build_pools
from synth_validation.runner import ExperimentRunner

FAMILIES = ("linear", "xgboost", "random_forest", "mlp")


def _dummy_architectures():
    return [
        ModelConfig(name="lin_0", model_class=object, params={}, family="linear"),
        ModelConfig(name="lin_1", model_class=object, params={}, family="linear"),
        ModelConfig(name="lin_2", model_class=object, params={}, family="linear"),
        ModelConfig(name="xgb_0", model_class=object, params={}, family="xgboost"),
        ModelConfig(name="xgb_1", model_class=object, params={}, family="xgboost"),
    ]


@dataclass(frozen=True)
class _FakeArchitecture:
    stable_id: str
    name: str
    family: str
    config_key: str
    model_class: Any = object
    params: dict = field(default_factory=dict)
    task_type: str = "regression"


class _FakeModelSelector:
    FAMILIES = FAMILIES

    def __init__(self, per_family=3):
        self.per_family = per_family

    def get_model_architectures(self):
        return [
            _FakeArchitecture(
                f"{role}-{family}-{index}", f"{role}_{family}_{index}", family,
                f"{role}-config-{family}-{index}",
            )
            for role in ("eval", "cal")
            for family in FAMILIES
            for index in range(self.per_family)
        ]


class _FakeRunner:
    def __init__(self, per_family=3):
        self.model_selector = _FakeModelSelector(per_family=per_family)
        self.verbose = False
        self.dataset_name = "fake_dataset"
        self.synth_method = "fake_generator"
        self.pool_config = PoolConfig(
            family_pool_size=per_family, n_eval=4, M_calibration=2
        )

    def _get_architecture_universes(self):
        architectures = self.model_selector.get_model_architectures()
        midpoint = len(architectures) // 2
        return architectures[:midpoint], architectures[midpoint:]

    def _build_model_pools(self, regime, m_cal, fold_idx, primary_h_eval=None, cal_seed=None):
        u_eval, u_cal = self._get_architecture_universes()
        return build_pools(
            u_eval, u_cal, regime, self.pool_config.n_eval, m_cal, 0,
            fold_idx if cal_seed is None else cal_seed, FAMILIES,
            primary_h_eval=primary_h_eval,
        )


class _LifecycleModelSelector(_FakeModelSelector):
    def __init__(self, per_family=3):
        super().__init__(per_family=per_family)
        self.training_ids = []
        self.family_by_id = {
            architecture.stable_id: architecture.family
            for architecture in self.get_model_architectures()
        }

    def train_model(self, config, X, y, random_seed=None):
        self.training_ids.append(config.stable_id)
        return SimpleNamespace(stable_id=config.stable_id)

    @staticmethod
    def evaluate_model(model, X, y):
        return {"loss": float(np.mean(y))}


class _LifecycleDataLoader:
    @staticmethod
    def load_uci_dataset(dataset_name):
        return pd.DataFrame({"feature": np.arange(24, dtype=float), "target": np.arange(24, dtype=float)})

    @staticmethod
    def prepare_data(X_train, X_test, y_train, y_test, task_type):
        return X_train, X_test, y_train, y_test, None


class _LifecycleCalibrator:
    loss_matrix = None
    real_losses = None

    @staticmethod
    def evaluate_calibrated_loss(model, X, y):
        return float(np.mean(y))

    @staticmethod
    def compute_weights_for_samples(y):
        return np.full(len(y), 1 / max(1, len(y)))


class _LifecycleGenerator:
    @staticmethod
    def generate(n_samples):
        return (
            pd.DataFrame({"feature": np.arange(n_samples, dtype=float)}),
            np.arange(n_samples, dtype=float),
        )


class _LifecycleRunner(_FakeRunner):
    def __init__(self, per_family=3):
        super().__init__(per_family=per_family)
        self.model_selector = _LifecycleModelSelector(per_family=per_family)
        self.pool_config = PoolConfig(
            family_pool_size=per_family, n_eval=4, M_calibration=2
        )
        self.data_loader = _LifecycleDataLoader()
        self.calibrator = _LifecycleCalibrator()
        self.ci_estimator = SimpleNamespace(compute_spearman=lambda left, right: (0.25, 0.5))
        self.metrics = SimpleNamespace(
            compute_rank_preservation_with_guarantees=lambda left, right: {"n": len(left)}
        )
        self.task_type = "regression"
        self.dataset_name = "tiny"
        self._best_hyperparams = None
        self.trained_ids = []
        self.fit_records = []
        self.generator_calls = 0

    def _init_calibration_registry(self, methods):
        return {
            method: self.calibrator if method == "alignment" else _LifecycleCalibrator()
            for method in methods
        }

    def _fit_calibrator_for_method(self, **kwargs):
        self.fit_records.append({
            "method": kwargs["method"],
            "X_synth_id": id(kwargs["X_synth"]),
            "y_synth_id": id(kwargs["y_synth"]),
            "X_real_id": id(kwargs["X_real_val"]),
            "model_ids": tuple(model.stable_id for model in kwargs["calibration_models"]),
        })

    def _train_generative_model_for_fold(self, *args, **kwargs):
        self.generator_calls += 1
        return _LifecycleGenerator()

    def _train_pool_model(self, config, X, y, role, fold_idx, seed_override=None):
        self.trained_ids.append(config.stable_id)
        return self.model_selector.train_model(config, X, y, random_seed=seed_override)

    @staticmethod
    def _pool_model_seed(config, role, fold_idx, seed_override=None):
        return (seed_override or 0) + fold_idx

    def _family_metric_slices(self, *args):
        return ExperimentRunner._family_metric_slices(self, *args)


def test_validate_and_build_pool_filters_by_family():
    archs = _dummy_architectures()
    families, pool = _validate_and_build_pool(archs, ["linear"], FAMILIES)
    assert families == ["linear"]
    assert len(pool) == 3
    assert all(a.family == "linear" for a in pool)


def test_validate_and_build_pool_unknown_family_raises():
    archs = _dummy_architectures()
    try:
        _validate_and_build_pool(archs, ["not_a_family"], FAMILIES)
        raise AssertionError("Expected ValueError for unknown family")
    except ValueError:
        pass


def test_default_family_compositions_has_expected_regimes():
    compositions = default_family_compositions(FAMILIES)
    assert compositions["random_mixed"] == list(FAMILIES)
    assert compositions["lofo_linear"] == ["xgboost", "random_forest", "mlp"]
    assert compositions["lofo_eval(linear)"] == list(FAMILIES)
    assert len(compositions) == 1 + len(FAMILIES) * 2


def test_family_composition_raises_when_pool_too_small():
    runner = _FakeRunner()
    with pytest.raises(ValueError, match="M_calibration=10"):
        run_family_composition_experiment(
            runner,
            compositions={"linear_only": ["linear"]},
            M_calibration=10,
            n_folds=2,
        )


def test_family_composition_unknown_family_raises():
    runner = _FakeRunner()
    try:
        run_family_composition_experiment(
            runner,
            compositions={"bogus": ["not_a_family"]},
            M_calibration=1,
        )
        raise AssertionError("Expected ValueError for unknown family")
    except ValueError:
        pass


def test_mcal_sweep_raises_when_pool_is_too_small():
    runner = _FakeRunner()
    with pytest.raises(ValueError, match="M_calibration=10"):
        run_mcal_sweep_experiment(
            runner,
            M_calibration_values=[10, 20],
            families=["linear"],  # pool size 3
            n_folds=2,
        )


def test_public_mcal_sweep_returns_nested_calibration_pools():
    runner = _LifecycleRunner(per_family=25)
    runner.pool_config = PoolConfig(
        family_pool_size=25, n_eval=8, M_calibration=50, cal_seed=17
    )
    sizes = [5, 10, 15, 20, 25, 30, 50]

    result = run_mcal_sweep_experiment(
        runner,
        M_calibration_values=sizes,
        n_folds=2,
        random_state=23,
    )

    assert set(result["M_calibration"]) == set(sizes)
    for _, fold_rows in result.groupby("fold"):
        pools = {
            int(row.M_calibration): row.h_cal_ids
            for row in fold_rows.itertuples()
        }
        for smaller, larger in zip(sizes, sizes[1:]):
            assert pools[larger][:smaller] == pools[smaller]


def test_public_mcal_sweep_shares_draw_across_methods_and_sizes():
    runner = _LifecycleRunner()
    methods = [
        "alignment", "bpr", "kmm", "density",
        "kmm_alignment_sum", "kmm_alignment_joint",
    ]
    result = run_mcal_sweep_experiment(
        runner,
        M_calibration_values=[1, 2],
        n_folds=2,
        calibration_methods=methods,
    )

    assert len(result) == 2 * 2 * len(methods)
    assert result.groupby("fold")["synthetic_draw_id"].nunique().eq(1).all()
    for _, fold_rows in result.groupby("fold"):
        for _, size_rows in fold_rows.groupby("M_calibration"):
            assert len({tuple(ids) for ids in size_rows["h_eval_ids"]}) == 1
            assert len({tuple(ids) for ids in size_rows["h_cal_ids"]}) == 1

    assert sum(record["method"] == "density" for record in runner.fit_records) == 2
    assert sum(record["method"] == "kmm" for record in runner.fit_records) == 2


@pytest.mark.parametrize(
    "regime,expected_absent_role,expected_present_role",
    [
        ("lofo_linear", "calibration", "evaluation"),
        ("lofo_eval(linear)", "evaluation", "calibration"),
    ],
)
def test_family_experiment_trains_only_selected_disjoint_architectures(
    regime, expected_absent_role, expected_present_role
):
    runner = _LifecycleRunner()
    result = run_family_composition_experiment(
        runner,
        compositions={regime: ["xgboost", "random_forest", "mlp"]},
        M_calibration=2,
        n_folds=2,
        synth_size_multiplier=1.0,
    )

    expected_trained_ids = set()
    for row in result.to_dict("records"):
        eval_ids = set(row["h_eval_ids"])
        cal_ids = set(row["h_cal_ids"])
        expected_trained_ids.update(eval_ids | cal_ids)
        assert len(eval_ids) == 4
        assert len(cal_ids) == 2
        assert not eval_ids & cal_ids
        calibration_families = {
            runner.model_selector.family_by_id[stable_id] for stable_id in cal_ids
        }
        evaluation_families = [
            runner.model_selector.family_by_id[stable_id] for stable_id in eval_ids
        ]
        expected_heldout_count = sum(
            family not in calibration_families for family in evaluation_families
        )
        assert row["family_metrics"]["heldout"]["n_eval"] == expected_heldout_count
        assert row["family_metrics"]["seen"]["n_eval"] == len(eval_ids) - expected_heldout_count
        ids_in_absent_role = cal_ids if expected_absent_role == "calibration" else eval_ids
        ids_in_present_role = cal_ids if expected_present_role == "calibration" else eval_ids
        assert all(runner.model_selector.family_by_id[stable_id] != "linear" for stable_id in ids_in_absent_role)
        assert any(runner.model_selector.family_by_id[stable_id] == "linear" for stable_id in ids_in_present_role)

    assert set(runner.trained_ids) == expected_trained_ids
    assert set(runner.trained_ids) == expected_trained_ids


def test_role_training_seeds_are_independent():
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner.pool_config = PoolConfig(eval_pool_seed=12, cal_seed=31)
    architecture = SimpleNamespace(stable_id="fixed-config-id")

    eval_seed = runner._pool_model_seed(architecture, "evaluation", 2)
    cal_seed = runner._pool_model_seed(architecture, "calibration", 2)
    runner.pool_config = PoolConfig(eval_pool_seed=12, cal_seed=99)
    eval_seed_after_cal_change = runner._pool_model_seed(architecture, "evaluation", 2)

    assert eval_seed != cal_seed
    assert eval_seed == eval_seed_after_cal_change


def test_fold_metadata_records_role_ids_seeds_and_random_mixed_slice():
    class _CI:
        @staticmethod
        def compute_spearman(left, right):
            return float(len(left)), 0.0

    class _RankMetrics:
        @staticmethod
        def compute_rank_preservation_with_guarantees(left, right):
            return {"n": len(left)}

    u_eval = [
        SimpleNamespace(stable_id=f"eval-{family}-{index}", family=family)
        for family in FAMILIES
        for index in range(2)
    ]
    u_cal = [
        SimpleNamespace(stable_id=f"cal-{family}-{index}", family=family)
        for family in FAMILIES
        for index in range(2)
    ]
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner.pool_config = PoolConfig(family_pool_size=2, n_eval=8, M_calibration=1)
    runner.model_selector = SimpleNamespace(FAMILIES=FAMILIES)
    runner.ci_estimator = _CI()
    runner.metrics = _RankMetrics()
    runner.verbose = False

    fold = {}
    pool_metadata = {
        "regime": "random_mixed",
        "excluded_family": None,
        "h_eval_ids": [a.stable_id for a in u_eval],
        "h_cal_ids": [u_cal[0].stable_id],
        "eval_pool_seed": 4,
        "cal_seed": 9,
        "cv_seed": 42,
        "fold_idx": 0,
    }
    losses = np.arange(len(u_eval), dtype=float)
    runner._attach_pool_metadata(
        fold, pool_metadata, u_eval, [u_cal[0]], losses, losses + 1, losses + 2
    )

    assert set(fold["trained_architecture_ids"]) == set(pool_metadata["h_eval_ids"]) | set(pool_metadata["h_cal_ids"])
    assert fold["family_metrics"]["seen"]["n_eval"] == len(u_eval)
    assert fold["family_metrics"]["heldout"]["n_eval"] == 0
    assert set(fold["eval_training_seeds"]) == set(pool_metadata["h_eval_ids"])
    assert set(fold["cal_training_seeds"]) == set(pool_metadata["h_cal_ids"])


def test_covariate_only_paths_do_not_count_h_cal_as_trained():
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner.pool_config = PoolConfig(family_pool_size=1, n_eval=4, M_calibration=1)
    runner.model_selector = SimpleNamespace(FAMILIES=FAMILIES)
    runner.ci_estimator = SimpleNamespace(compute_spearman=lambda left, right: (0.0, 0.0))
    runner.metrics = SimpleNamespace(compute_rank_preservation_with_guarantees=lambda left, right: {})
    runner.verbose = False
    h_eval = [SimpleNamespace(stable_id=f"e-{family}", family=family) for family in FAMILIES]
    h_cal = [SimpleNamespace(stable_id="c-linear", family="linear")]
    metadata = {
        "regime": "random_mixed", "excluded_family": None,
        "h_eval_ids": [a.stable_id for a in h_eval], "h_cal_ids": ["c-linear"],
        "eval_pool_seed": 0, "cal_seed": 0, "h_cal_trained": False,
    }
    losses = np.arange(4, dtype=float)
    fold = {}
    runner._attach_pool_metadata(fold, metadata, h_eval, h_cal, losses, losses, losses)
    assert "c-linear" not in fold["trained_architecture_ids"]


def test_family_rows_use_canonical_regime_names():
    runner = _LifecycleRunner()
    result = run_family_composition_experiment(
        runner,
        compositions={"lofo_linear": ["xgboost", "random_forest", "mlp"]},
        M_calibration=2,
        n_folds=2,
    )
    assert set(result["regime"]) == {"lofo_cal(linear)"}
    assert set(result["composition_name"]) == {"lofo_linear"}


def test_family_experiment_keeps_legacy_single_method_keyword():
    result = run_family_composition_experiment(
        _LifecycleRunner(),
        compositions={"random_mixed": list(FAMILIES)},
        M_calibration=2,
        n_folds=2,
        calibration_method="alignment",
    )
    assert set(result["calibration_method"]) == {"alignment"}


def test_six_family_methods_share_draw_and_pools_and_fit_controls_once_per_fold():
    runner = _LifecycleRunner()
    methods = [
        "alignment", "bpr", "kmm", "density",
        "kmm_alignment_sum", "kmm_alignment_joint",
    ]
    compositions = {
        "random_mixed": list(FAMILIES),
        "lofo_linear": [family for family in FAMILIES if family != "linear"],
    }

    result = run_family_composition_experiment(
        runner,
        compositions=compositions,
        M_calibration=2,
        n_folds=2,
        calibration_methods=methods,
    )

    assert len(result) == 2 * len(compositions) * len(methods)
    assert set(result["calibration_method"]) == set(methods)
    assert runner.generator_calls == 2
    assert result.groupby("fold")["synthetic_draw_id"].nunique().eq(1).all()
    assert result.groupby(["fold", "regime"])["synthetic_draw_id"].nunique().eq(1).all()
    shared_seed_columns = [
        "eval_pool_seed", "cal_seed", "cv_seed", "calibration_split_seed",
        "architecture_universe_seed", "global_random_seed", "pool_seed",
    ]
    assert result.groupby(["fold", "regime"])[shared_seed_columns].nunique().eq(1).all().all()
    for _, fold_regime_rows in result.groupby(["fold", "regime"]):
        assert len({tuple(ids) for ids in fold_regime_rows["h_eval_ids"]}) == 1
        assert len({tuple(ids) for ids in fold_regime_rows["h_cal_ids"]}) == 1

    for fold_records in pd.DataFrame(runner.fit_records).groupby("X_synth_id"):
        assert fold_records[1]["X_real_id"].nunique() == 1
        assert fold_records[1]["y_synth_id"].nunique() == 1

    controls = [record for record in runner.fit_records if record["method"] in {"density", "kmm"}]
    assert sum(record["method"] == "density" for record in controls) == 2
    assert sum(record["method"] == "kmm" for record in controls) == 2

    model_methods = {"alignment", "bpr", "kmm_alignment_sum", "kmm_alignment_joint"}
    model_fit_groups = {}
    for record in runner.fit_records:
        if record["method"] in model_methods:
            model_fit_groups.setdefault(
                (record["X_synth_id"], record["model_ids"]), set()
            ).add(record["method"])
    assert len(model_fit_groups) == 4
    assert all(fitted_methods == model_methods for fitted_methods in model_fit_groups.values())


def test_standard_runner_paths_reject_multiple_pool_regimes():
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner.pool_config = PoolConfig(regimes=("random_mixed", "lofo_cal(linear)"))
    with pytest.raises(ValueError, match="exactly one pool regime"):
        runner._standard_pool_regime()
    runner.pool_config = PoolConfig(regimes=("lofo_cal(linear)",))
    assert runner._standard_pool_regime() == "lofo_cal(linear)"


def test_loss_sort_candidates_come_only_from_u_cal():
    fake = _FakeRunner()
    u_eval, u_cal = fake._get_architecture_universes()
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner.pool_config = fake.pool_config
    runner.model_selector = fake.model_selector
    runner._architecture_universes = (u_eval, u_cal)

    m_cal, candidates = runner._loss_sort_candidates("lofo_cal(linear)", None)
    assert m_cal == fake.pool_config.M_calibration
    assert {a.stable_id for a in candidates} <= {a.stable_id for a in u_cal}
    assert not {a.stable_id for a in candidates} & {a.stable_id for a in u_eval}
    assert all(a.family != "linear" for a in candidates)
    with pytest.raises(ValueError, match="eligible U_cal candidates"):
        runner._loss_sort_candidates("lofo_cal(linear)", 100)


if __name__ == "__main__":
    tests = [
        test_validate_and_build_pool_filters_by_family,
        test_validate_and_build_pool_unknown_family_raises,
        test_default_family_compositions_has_expected_regimes,
        test_family_composition_raises_when_pool_too_small,
        test_family_composition_unknown_family_raises,
        test_mcal_sweep_raises_when_pool_is_too_small,
    ]
    for test in tests:
        test()
        print(f"OK: {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
