"""Architecture-universe and role-specific experiment pool utilities.

The universes are partitioned by configuration identity, not by a minimum
hyperparameter distance. Family-level transfer is tested with LOFO regimes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from .utils import RANDOM_SEED


LOG_SCALE_PARAMETER_NAMES = frozenset({
    "alpha", "C", "learning_rate", "reg_alpha", "reg_lambda",
    "lambda", "lambda_reg", "gamma", "min_child_weight",
})


@dataclass(frozen=True)
class PoolConfig:
    """Sizes and seeds controlling architecture-pool construction."""

    family_pool_size: int = 25
    n_eval: int = 50
    M_calibration: int = 50
    universe_seed: int = RANDOM_SEED
    eval_pool_seed: int = 0
    cal_seed: int = 0
    regimes: Tuple[str, ...] = ("random_mixed",)

    def __post_init__(self) -> None:
        if self.family_pool_size <= 0 or self.n_eval <= 0 or self.M_calibration <= 0:
            raise ValueError(
                "family_pool_size, n_eval, and M_calibration must all be positive."
            )
        if not self.regimes:
            raise ValueError("At least one pool regime must be configured.")


def assert_disjoint_pools(h_eval: Sequence[Any], h_cal: Sequence[Any]) -> None:
    """Raise when evaluation and calibration configurations overlap."""
    eval_ids = [architecture.config_key for architecture in h_eval]
    cal_ids = [architecture.config_key for architecture in h_cal]
    if len(eval_ids) != len(set(eval_ids)):
        raise ValueError("H_eval contains duplicate config_key values.")
    if len(cal_ids) != len(set(cal_ids)):
        raise ValueError("H_cal contains duplicate config_key values.")
    overlap = set(eval_ids) & set(cal_ids)
    if overlap:
        raise ValueError(f"H_eval and H_cal overlap by config_key: {sorted(overlap)}")


def assert_disjoint_universes(
    u_eval: Sequence[Any], u_cal: Sequence[Any]
) -> None:
    """Raise when architecture universes overlap or contain duplicate configs."""
    eval_ids = [architecture.config_key for architecture in u_eval]
    cal_ids = [architecture.config_key for architecture in u_cal]
    if len(eval_ids) != len(set(eval_ids)):
        raise ValueError("U_eval contains duplicate config_key values.")
    if len(cal_ids) != len(set(cal_ids)):
        raise ValueError("U_cal contains duplicate config_key values.")
    overlap = set(eval_ids) & set(cal_ids)
    if overlap:
        raise ValueError(f"U_eval and U_cal overlap by config_key: {sorted(overlap)}")


def _numeric_value(value: Any) -> float | None:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def _parameter_ranges(architectures: Sequence[Any]) -> Dict[Tuple[str, str, int], Tuple[float, float]]:
    ranges: Dict[Tuple[str, str, int], Tuple[float, float]] = {}
    grouped: Dict[str, list[Any]] = {}
    for architecture in architectures:
        class_key = f"{architecture.model_class.__module__}.{architecture.model_class.__qualname__}"
        grouped.setdefault(class_key, []).append(architecture)

    for class_key, group in grouped.items():
        keys = set().union(*(
            set(architecture.params) - {"random_state"}
            for architecture in group
        ))
        for key in keys:
            values = [architecture.params[key] for architecture in group if key in architecture.params]
            if values and all(isinstance(value, (tuple, list)) for value in values):
                width = max(len(value) for value in values)
                for index in range(width):
                    numbers = [
                        number for value in values if len(value) > index
                        if (number := _numeric_value(value[index])) is not None
                    ]
                    if numbers:
                        if key in LOG_SCALE_PARAMETER_NAMES and min(numbers) > 0:
                            numbers = [math.log(number) for number in numbers]
                        ranges[(class_key, key, index)] = (min(numbers), max(numbers))
            else:
                numbers = [number for value in values if (number := _numeric_value(value)) is not None]
                if numbers:
                    if key in LOG_SCALE_PARAMETER_NAMES and min(numbers) > 0:
                        numbers = [math.log(number) for number in numbers]
                    ranges[(class_key, key, -1)] = (min(numbers), max(numbers))
    return ranges


def _normalized_numeric_difference(
    left: Any,
    right: Any,
    bounds: Tuple[float, float],
    log_scale: bool,
) -> float:
    left_value = _numeric_value(left)
    right_value = _numeric_value(right)
    if left_value is None or right_value is None:
        return float(left != right)
    if log_scale:
        if left_value <= 0 or right_value <= 0:
            return float(left_value != right_value)
        left_value = math.log(left_value)
        right_value = math.log(right_value)
    low, high = bounds
    return abs(left_value - right_value) / (high - low) if high > low else 0.0


def _architecture_distance_with_ranges(
    left: Any,
    right: Any,
    ranges: Dict[Tuple[str, str, int], Tuple[float, float]],
) -> float:
    distances = [
        float(left.family != right.family),
        float(left.task_type != right.task_type),
        float(left.model_class is not right.model_class),
    ]
    left_params = {key: value for key, value in left.params.items() if key != "random_state"}
    right_params = {key: value for key, value in right.params.items() if key != "random_state"}
    class_key = f"{left.model_class.__module__}.{left.model_class.__qualname__}"
    for key in sorted(set(left_params) | set(right_params)):
        if key not in left_params or key not in right_params:
            distances.append(1.0)
            continue
        left_value, right_value = left_params[key], right_params[key]
        if left.model_class is not right.model_class:
            distances.append(float(left_value != right_value))
        elif isinstance(left_value, (tuple, list)) and isinstance(right_value, (tuple, list)):
            if len(left_value) != len(right_value):
                distances.append(1.0)
                continue
            for index, (a, b) in enumerate(zip(left_value, right_value)):
                bounds = ranges.get((class_key, key, index), (0.0, 0.0))
                distances.append(_normalized_numeric_difference(
                    a, b, bounds, key in LOG_SCALE_PARAMETER_NAMES
                ))
        else:
            bounds = ranges.get((class_key, key, -1), (0.0, 0.0))
            distances.append(_normalized_numeric_difference(
                left_value, right_value, bounds, key in LOG_SCALE_PARAMETER_NAMES
            ))
    return float(math.sqrt(sum(distance ** 2 for distance in distances)))


def architecture_distance(
    left: Any,
    right: Any,
    reference_architectures: Sequence[Any],
) -> float:
    """Return normalized Euclidean hyperparameter distance.

    Numeric parameters are range-scaled within estimator class; names in
    ``LOG_SCALE_PARAMETER_NAMES`` are log-transformed first. Categorical
    mismatches, family/class/task mismatches, and missing fields contribute 1.
    ``random_state`` is excluded because it is a fit seed, not an architecture.
    """
    return _architecture_distance_with_ranges(
        left, right, _parameter_ranges(reference_architectures)
    )


def _parse_regime(regime: str, families: Sequence[str]) -> Tuple[str, str]:
    if regime == "random_mixed":
        return "random_mixed", ""
    if regime.startswith("cal_families(") and regime.endswith(")"):
        requested = regime[len("cal_families("):-1].split(",")
        unknown = set(requested) - set(families)
        if unknown:
            raise ValueError(f"Unknown families in regime '{regime}': {sorted(unknown)}.")
        return "cal_families", ",".join(dict.fromkeys(requested))
    if regime.startswith("lofo_cal(") and regime.endswith(")"):
        family = regime[len("lofo_cal("):-1]
        kind = "lofo_cal"
    elif regime.startswith("lofo_eval(") and regime.endswith(")"):
        family = regime[len("lofo_eval("):-1]
        kind = "lofo_eval"
    elif regime.startswith("eval_only(") and regime.endswith(")"):
        family = regime[len("eval_only("):-1]
        kind = "eval_only"
    elif regime.startswith("lofo_"):
        family = regime[len("lofo_"):]
        kind = "lofo_cal"
    elif regime.endswith("_only"):
        family = regime[:-len("_only")]
        kind = "family_only"
    else:
        raise ValueError(f"Unknown pool regime '{regime}'.")
    if family not in families:
        raise ValueError(f"Unknown family '{family}' in regime '{regime}'.")
    return kind, family


def _stratified_sample(
    architectures: Sequence[Any],
    n_samples: int,
    families: Sequence[str],
    rng: np.random.Generator,
) -> list[Any]:
    if n_samples > len(architectures):
        raise ValueError(
            f"Requested {n_samples} evaluation architectures, but only "
            f"{len(architectures)} are available."
        )
    if n_samples < len(families):
        raise ValueError(
            f"n_eval={n_samples} is too small to include all {len(families)} "
            "required families."
        )

    family_pools = {
        family: [a for a in architectures if a.family == family]
        for family in families
    }
    empty_families = [family for family, pool in family_pools.items() if not pool]
    if empty_families:
        raise ValueError(f"Evaluation universe has no architectures for {empty_families}.")

    quotas = {family: n_samples // len(families) for family in families}
    remainder_families = rng.permutation(np.asarray(families, dtype=object))[:n_samples % len(families)]
    for family in remainder_families:
        quotas[family] += 1
    selected = []
    for family, quota in quotas.items():
        pool = family_pools[family]
        if quota > len(pool):
            raise ValueError(
                f"Cannot stratify n_eval={n_samples}: family '{family}' has "
                f"{len(pool)} architectures but needs {quota}."
            )
        indices = rng.choice(len(pool), size=quota, replace=False)
        selected.extend(pool[index] for index in indices)
    rng.shuffle(selected)
    return selected


def build_pools(
    u_eval: Sequence[Any],
    u_cal: Sequence[Any],
    regime: str,
    n_eval: int,
    m_cal: int,
    eval_pool_seed: int,
    cal_seed: int,
    family_universe: Sequence[str],
    primary_h_eval: Sequence[Any] | None = None,
    nested_calibration_order: Sequence[str] | None = None,
) -> Tuple[list[Any], list[Any], Dict[str, Any]]:
    """Build fixed-size, role-disjoint evaluation and calibration pools."""
    assert_disjoint_universes(u_eval, u_cal)
    if n_eval <= 0 or m_cal <= 0:
        raise ValueError(f"Pool sizes must be positive; n_eval={n_eval}, m_cal={m_cal}.")

    kind, excluded_family = _parse_regime(regime, family_universe)
    eval_families = list(family_universe)
    if kind == "lofo_eval":
        eval_families.remove(excluded_family)
    elif kind == "eval_only":
        eval_families = [excluded_family]
    if primary_h_eval is not None:
        h_eval = list(primary_h_eval)
        primary_keys = [architecture.config_key for architecture in h_eval]
        eval_keys = {architecture.config_key for architecture in u_eval}
        if len(h_eval) != n_eval:
            raise ValueError(
                f"primary_h_eval has {len(h_eval)} architectures; expected n_eval={n_eval}."
            )
        if len(primary_keys) != len(set(primary_keys)):
            raise ValueError("primary_h_eval contains duplicate config_key values.")
        if not set(primary_keys) <= eval_keys:
            raise ValueError("primary_h_eval contains configurations outside U_eval.")
        missing_families = set(eval_families) - {architecture.family for architecture in h_eval}
        if missing_families:
            raise ValueError(
                f"primary_h_eval is missing required families: {sorted(missing_families)}."
            )
    if primary_h_eval is not None and kind not in ("lofo_eval", "eval_only"):
        h_eval = list(primary_h_eval)
    else:
        eval_rng = np.random.default_rng(eval_pool_seed)
        h_eval = _stratified_sample(
            u_eval,
            n_eval,
            eval_families,
            eval_rng,
        )

    cal_families = list(family_universe)
    if kind == "lofo_cal":
        cal_families.remove(excluded_family)
    elif kind == "family_only":
        cal_families = [excluded_family]
    elif kind == "cal_families":
        cal_families = excluded_family.split(",")
    cal_pool = [a for a in u_cal if a.family in cal_families]
    if m_cal > len(cal_pool):
        sizes = {family: sum(a.family == family for a in u_cal) for family in cal_families}
        raise ValueError(
            f"Regime '{regime}' requests M_calibration={m_cal}, but its "
            f"U_cal pool has {len(cal_pool)} architectures by family: {sizes}."
        )

    cal_rng = np.random.default_rng(cal_seed)
    if nested_calibration_order is not None:
        order_by_key = {key: index for index, key in enumerate(nested_calibration_order)}
        cal_pool.sort(key=lambda architecture: order_by_key.get(architecture.config_key, len(order_by_key)))
    else:
        cal_order = cal_rng.permutation(len(cal_pool))
        cal_pool = [cal_pool[index] for index in cal_order]
    if kind == "lofo_eval":
        required = [a for a in cal_pool if a.family == excluded_family]
        if not required:
            raise ValueError(
                f"Regime '{regime}' requires family '{excluded_family}' in H_cal, "
                "but U_cal has no such architectures."
            )
        if cal_pool[0].family != excluded_family:
            required_index = next(
                index for index, architecture in enumerate(cal_pool)
                if architecture.family == excluded_family
            )
            cal_pool[0], cal_pool[required_index] = cal_pool[required_index], cal_pool[0]
        h_cal = cal_pool[:m_cal]
        if not any(a.family == excluded_family for a in h_cal):
            raise ValueError(
                f"Could not sample M_calibration={m_cal} architectures with "
                f"family '{excluded_family}' represented in regime '{regime}'."
            )
    else:
        h_cal = cal_pool[:m_cal]

    assert_disjoint_pools(h_eval, h_cal)
    eval_families_present = {a.family for a in h_eval}
    cal_families_present = {a.family for a in h_cal}
    if kind == "lofo_cal" and (
        excluded_family in cal_families_present or excluded_family not in eval_families_present
    ):
        raise ValueError(f"Family-exclusion invariant failed for regime '{regime}'.")
    if kind == "lofo_eval" and (
        excluded_family in eval_families_present or excluded_family not in cal_families_present
    ):
        raise ValueError(f"Family-exclusion invariant failed for regime '{regime}'.")
    if kind == "eval_only" and eval_families_present != {excluded_family}:
        raise ValueError(f"Eval-only invariant failed for regime '{regime}'.")

    distance_ranges = _parameter_ranges((*u_eval, *u_cal))
    metadata = {
        "regime": regime,
        "excluded_family": excluded_family or None,
        "h_eval_ids": [a.stable_id for a in h_eval],
        "h_cal_ids": [a.stable_id for a in h_cal],
        "eval_pool_seed": eval_pool_seed,
        "cal_seed": cal_seed,
        "n_eval": len(h_eval),
        "M_calibration": len(h_cal),
        "nn_distance_to_cal": {
            architecture.stable_id: min(
                (
                    _architecture_distance_with_ranges(architecture, calibration_arch, distance_ranges)
                    for calibration_arch in h_cal
                ),
                default=np.nan,
            )
            for architecture in h_eval
        },
    }
    return h_eval, h_cal, metadata