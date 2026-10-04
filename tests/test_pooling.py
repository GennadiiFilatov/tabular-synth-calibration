import os
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synth_validation.pooling import (
    PoolConfig,
    architecture_distance,
    assert_disjoint_pools,
    build_pools,
)
from synth_validation.models import ModelConfig, ModelSelectionFramework
import synth_validation.models as models_module
from synth_validation.utils import RANDOM_SEED


FAMILIES = ("linear", "xgboost", "random_forest", "mlp")


@dataclass(frozen=True)
class _Architecture:
    stable_id: str
    family: str
    config_key: str
    model_class: Any = object
    params: dict = field(default_factory=dict)
    task_type: str = "classification"


def _universes(per_family=4):
    u_eval = [
        _Architecture(f"eval-{family}-{index}", family, f"eval-config-{family}-{index}")
        for family in FAMILIES
        for index in range(per_family)
    ]
    u_cal = [
        _Architecture(f"cal-{family}-{index}", family, f"cal-config-{family}-{index}")
        for family in FAMILIES
        for index in range(per_family)
    ]
    return u_eval, u_cal


@pytest.mark.parametrize(
    "regime",
    ["random_mixed", *(f"lofo_cal({family})" for family in FAMILIES),
     *(f"lofo_eval({family})" for family in FAMILIES)],
)
def test_pools_are_fixed_size_disjoint_and_reproducible(regime):
    u_eval, u_cal = _universes(per_family=20)
    h_eval, h_cal, metadata = build_pools(
        u_eval, u_cal, regime, n_eval=12, m_cal=10,
        eval_pool_seed=31, cal_seed=9, family_universe=FAMILIES,
    )
    repeated_eval, repeated_cal, _ = build_pools(
        u_eval, u_cal, regime, n_eval=12, m_cal=10,
        eval_pool_seed=31, cal_seed=9, family_universe=FAMILIES,
    )
    assert len(h_eval) == len(repeated_eval) == 12
    assert len(h_cal) == len(repeated_cal) == 10
    assert [a.stable_id for a in h_eval] == [a.stable_id for a in repeated_eval]
    assert [a.stable_id for a in h_cal] == [a.stable_id for a in repeated_cal]
    assert metadata["h_eval_ids"] == [a.stable_id for a in h_eval]
    assert_disjoint_pools(h_eval, h_cal)


def test_calibration_seed_does_not_change_primary_eval_pool():
    u_eval, u_cal = _universes(per_family=20)
    first, first_cal, _ = build_pools(
        u_eval, u_cal, "random_mixed", 12, 10, 31, 9, FAMILIES,
    )
    second, second_cal, _ = build_pools(
        u_eval, u_cal, "random_mixed", 12, 10, 31, 10, FAMILIES,
    )
    assert [a.stable_id for a in first] == [a.stable_id for a in second]
    assert [a.stable_id for a in first_cal] != [a.stable_id for a in second_cal]


def test_eval_seed_controls_remainder_quotas_and_changes_eval_pool():
    u_eval, u_cal = _universes(per_family=20)
    seed = 31
    h_eval, _, _ = build_pools(
        u_eval, u_cal, "random_mixed", 10, 5, seed, 7, FAMILIES
    )
    expected_remainder_families = set(np.random.default_rng(seed).permutation(FAMILIES)[:2])
    family_counts = {family: sum(a.family == family for a in h_eval) for family in FAMILIES}
    assert set(family_counts.values()) == {2, 3}
    assert {family for family, count in family_counts.items() if count == 3} == expected_remainder_families

    other_eval, _, _ = build_pools(
        u_eval, u_cal, "random_mixed", 10, 5, seed + 1, 7, FAMILIES
    )
    assert [a.config_key for a in h_eval] != [a.config_key for a in other_eval]


def test_primary_h_eval_requires_size_membership_and_all_families():
    u_eval, u_cal = _universes(per_family=20)
    primary_h_eval, _, _ = build_pools(
        u_eval, u_cal, "random_mixed", 12, 5, 31, 7, FAMILIES
    )
    h_eval, _, _ = build_pools(
        u_eval, u_cal, "lofo_cal(linear)", 12, 5, 31, 7, FAMILIES,
        primary_h_eval=primary_h_eval,
    )
    assert [a.config_key for a in h_eval] == [a.config_key for a in primary_h_eval]

    with pytest.raises(ValueError, match="expected n_eval"):
        build_pools(
            u_eval, u_cal, "random_mixed", 12, 5, 31, 7, FAMILIES,
            primary_h_eval=primary_h_eval[:-1],
        )

    outside = _Architecture("outside", "linear", "outside-config")
    invalid_membership = [outside, *primary_h_eval[1:]]
    with pytest.raises(ValueError, match="outside U_eval"):
        build_pools(
            u_eval, u_cal, "random_mixed", 12, 5, 31, 7, FAMILIES,
            primary_h_eval=invalid_membership,
        )

    missing_family = [a for a in primary_h_eval if a.family != "linear"]
    missing_keys = {architecture.config_key for architecture in missing_family}
    missing_family.extend(
        architecture
        for architecture in u_eval
        if architecture.family == "xgboost"
        and architecture.config_key not in missing_keys
    )
    missing_family = missing_family[:12]
    with pytest.raises(ValueError, match="missing required families"):
        build_pools(
            u_eval, u_cal, "random_mixed", 12, 5, 31, 7, FAMILIES,
            primary_h_eval=missing_family,
        )


def test_calibration_pools_are_nested_across_sweep_sizes():
    u_eval, u_cal = _universes(per_family=25)
    pools = [
        build_pools(u_eval, u_cal, "random_mixed", 12, size, 31, 71, FAMILIES)[1]
        for size in (10, 20, 50)
    ]
    keys = [[architecture.config_key for architecture in pool] for pool in pools]
    assert keys[0] == keys[1][:10]
    assert keys[1] == keys[2][:20]


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_universes_have_no_cross_config_duplicates_ignoring_random_state(task_type):
    selector = ModelSelectionFramework(task_type=task_type)
    u_eval, u_cal = selector.get_architecture_universes()
    assert not ({a.config_key for a in u_eval} & {a.config_key for a in u_cal})


def test_config_key_normalizes_numpy_scalars_and_ignores_random_state():
    from sklearn.linear_model import Ridge

    first_key, first_id = ModelSelectionFramework._architecture_identity(
        "linear", "regression", Ridge,
        {"alpha": np.int64(7), "random_state": np.int64(1)},
    )
    second_key, second_id = ModelSelectionFramework._architecture_identity(
        "linear", "regression", Ridge,
        {"alpha": 7, "random_state": 2},
    )
    assert first_key == second_key
    assert first_id == second_id


def test_architecture_distance_is_symmetric_and_zero_for_identical_configs():
    first = SimpleNamespace(
        config_key="first", family="linear", task_type="regression",
        model_class=object, params={"alpha": 0.01, "random_state": 1},
    )
    second = SimpleNamespace(
        config_key="second", family="linear", task_type="regression",
        model_class=object, params={"alpha": 0.1, "random_state": 9},
    )
    reference = [first, second]

    assert architecture_distance(first, first, reference) == 0.0
    assert architecture_distance(first, second, reference) == architecture_distance(second, first, reference)


@pytest.mark.parametrize("family", FAMILIES)
def test_lofo_family_is_present_only_in_opposite_role(family):
    u_eval, u_cal = _universes(per_family=20)
    h_eval, h_cal, _ = build_pools(
        u_eval, u_cal, f"lofo_cal({family})", 12, 10, 31, 9, FAMILIES,
    )
    assert family not in {a.family for a in h_cal}
    assert family in {a.family for a in h_eval}

    h_eval, h_cal, _ = build_pools(
        u_eval, u_cal, f"lofo_eval({family})", 12, 10, 31, 9, FAMILIES,
    )
    assert family not in {a.family for a in h_eval}
    assert family in {a.family for a in h_cal}


def test_disjoint_pool_check_detects_overlap():
    shared = _Architecture("same", "linear", "same-config")
    with pytest.raises(ValueError, match="overlap by config_key"):
        assert_disjoint_pools([shared], [shared])


def test_insufficient_calibration_pool_raises_with_sizes():
    u_eval, u_cal = _universes(per_family=2)
    with pytest.raises(ValueError, match="by family"):
        build_pools(u_eval, u_cal, "lofo_cal(linear)", 4, 7, 0, 0, FAMILIES)


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_default_architecture_universes_preserve_legacy_catalog(task_type):
    selector = ModelSelectionFramework(task_type=task_type)
    legacy = selector.get_model_architectures()
    u_eval, u_cal = selector.get_architecture_universes()

    assert len(legacy) == 65
    assert len(u_eval) == len(u_cal) == 100
    assert {a.stable_id for a in legacy} <= (
        {a.stable_id for a in u_eval} | {a.stable_id for a in u_cal}
    )
    assert not ({a.stable_id for a in u_eval} & {a.stable_id for a in u_cal})
    assert all(sum(a.family == family for a in u_eval) == 25 for family in FAMILIES)
    assert all(sum(a.family == family for a in u_cal) == 25 for family in FAMILIES)


def test_default_sizes_hold_for_every_configured_regime():
    selector = ModelSelectionFramework(task_type="classification")
    u_eval, u_cal = selector.get_architecture_universes()
    config = PoolConfig()

    for regime in config.regimes:
        h_eval, h_cal, _ = build_pools(
            u_eval,
            u_cal,
            regime,
            config.n_eval,
            config.M_calibration,
            config.eval_pool_seed,
            config.cal_seed,
            selector.FAMILIES,
        )
        assert len(h_eval) == len(h_cal) == 50
        assert not ({a.stable_id for a in h_eval} & {a.stable_id for a in h_cal})


def test_architecture_universes_are_deterministic_and_do_not_instantiate(monkeypatch):
    calls = []
    monkeypatch.setattr(models_module, "LogisticRegression", lambda **params: calls.append(params))
    first = ModelSelectionFramework().get_architecture_universes(family_pool_size=2, seed=73)
    second = ModelSelectionFramework().get_architecture_universes(family_pool_size=2, seed=73)

    first_ids = [[architecture.stable_id for architecture in pool] for pool in first]
    second_ids = [[architecture.stable_id for architecture in pool] for pool in second]
    assert first_ids == second_ids
    assert calls == []


def test_duplicate_architecture_stable_ids_raise():
    duplicate_configs = [
        ModelConfig("one", object, {}, family="linear", config_key="duplicate", stable_id="duplicate"),
        ModelConfig("two", object, {}, family="linear", config_key="duplicate", stable_id="duplicate"),
    ]
    with pytest.raises(ValueError, match="duplicate config_key"):
        ModelSelectionFramework._validate_unique_architecture_ids(duplicate_configs)


def test_pool_config_defaults_use_project_seed_for_universes():
    config = PoolConfig()
    assert config.universe_seed == RANDOM_SEED
    assert config.family_pool_size == 25 and config.n_eval == 50


def test_config_key_distinguishes_int_from_float_but_not_numpy_floats():
    from sklearn.linear_model import Ridge

    def identity(alpha):
        return ModelSelectionFramework._architecture_identity(
            "linear", "regression", Ridge, {"alpha": alpha}
        )

    assert identity(7) != identity(7.0)
    assert identity(np.float64(7.0)) == identity(7.0)
    assert identity(np.int64(7)) == identity(7)


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_universes_have_no_duplicate_configs_within_each_universe(task_type):
    u_eval, u_cal = ModelSelectionFramework(task_type=task_type).get_architecture_universes()
    for universe in (u_eval, u_cal):
        assert len({a.config_key for a in universe}) == len(universe)
        assert len({a.stable_id for a in universe}) == len(universe)


def test_universe_partition_is_random_and_depends_on_universe_seed():
    selector = ModelSelectionFramework(task_type="regression")
    first_eval, _ = selector.get_architecture_universes(seed=1)
    second_eval, _ = selector.get_architecture_universes(seed=2)
    assert {a.stable_id for a in first_eval} != {a.stable_id for a in second_eval}


def test_default_pools_have_exact_family_quotas_for_all_regimes():
    u_eval, u_cal = ModelSelectionFramework(task_type="regression").get_architecture_universes()
    regimes = [
        "random_mixed",
        *(f"lofo_cal({family})" for family in FAMILIES),
        *(f"lofo_eval({family})" for family in FAMILIES),
    ]
    for regime in regimes:
        h_eval, _, _ = build_pools(u_eval, u_cal, regime, 50, 10, 0, 0, FAMILIES)
        counts = {family: sum(a.family == family for a in h_eval) for family in FAMILIES}
        assert len(h_eval) == 50
        if regime.startswith("lofo_eval("):
            excluded = regime[len("lofo_eval("):-1]
            assert counts.pop(excluded) == 0
            assert sorted(counts.values()) == [16, 17, 17]
        else:
            assert sorted(counts.values()) == [12, 12, 13, 13]


def test_legacy_lofo_names_are_accepted():
    u_eval, u_cal = _universes(per_family=20)
    legacy = build_pools(u_eval, u_cal, "lofo_linear", 12, 10, 31, 9, FAMILIES)
    canonical = build_pools(u_eval, u_cal, "lofo_cal(linear)", 12, 10, 31, 9, FAMILIES)
    assert [a.config_key for a in legacy[1]] == [a.config_key for a in canonical[1]]


def test_architecture_distance_uses_log_scale_for_log_parameters():
    def arch(alpha):
        return SimpleNamespace(
            config_key=str(alpha), family="linear", task_type="regression",
            model_class=object, params={"alpha": alpha},
        )

    reference = [arch(0.01), arch(0.1), arch(1.0), arch(10.0)]
    first = architecture_distance(reference[0], reference[1], reference)
    second = architecture_distance(reference[1], reference[2], reference)
    assert first == pytest.approx(second)
    assert first == pytest.approx(1 / 3)


def test_pool_metadata_records_nearest_calibration_distance():
    u_eval, u_cal = ModelSelectionFramework(task_type="regression").get_architecture_universes()
    h_eval, h_cal, metadata = build_pools(u_eval, u_cal, "random_mixed", 50, 10, 0, 0, FAMILIES)
    distances = metadata["nn_distance_to_cal"]
    reference = (*u_eval, *u_cal)

    assert set(distances) == {a.stable_id for a in h_eval}
    for architecture in h_eval[:5]:
        expected = min(architecture_distance(architecture, c, reference) for c in h_cal)
        assert distances[architecture.stable_id] == pytest.approx(expected)
        assert expected > 0