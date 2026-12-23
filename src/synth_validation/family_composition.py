"""
Model-family dependence of synthetic-data calibration (WP1 extension).

This module measures calibration transfer across four model families using
disjoint architecture universes ``U_eval`` and ``U_cal``. Each fold draws
``H_eval`` only from ``U_eval`` and ``H_cal`` only from ``U_cal``.

- ``run_family_composition_experiment`` varies random-mixed,
    calibration-family-out (LOFO_cal), and evaluation-family-out (LOFO_eval)
    restrictions while keeping configured pool sizes fixed.
- ``run_mcal_sweep_experiment`` fixes calibration-family composition and
    varies ``M_calibration``.

Both functions reuse an already-configured ``ExperimentRunner`` and share one
synthetic draw across regimes within a fold. Family runs compare model-loss
methods (alignment, bpr, and KMM-alignment) with covariate-only
density/KMM controls, which are fitted once per fold.
"""

import warnings
import hashlib
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from .calibrator import PPICalibration
from .confidence import ConfidenceIntervalEstimator
from .experiment_artifacts import write_experiment_artifacts
from .metrics import EvaluationMetrics
from .pooling import PoolConfig, build_pools
from .runner import ExperimentRunner
from .utils import CV_RANDOM_STATE, DEFAULT_FIGURES_DIR, RANDOM_SEED

# Only these calibration methods expose a per-sample loss matrix over H_cal,
# so only these are meaningfully affected by the family composition of H_cal.
_MODEL_LOSS_BASED_METHODS = (
    "alignment", "bpr", "entropy_balancing",
    "kmm_alignment_sum", "kmm_alignment_joint", "kmm_alignment_loss",
)
_COVARIATE_ONLY_METHODS = ("density", "kmm")
_PAIRWISE_HCAL_INVARIANT_METHODS = ("density", "kmm", "ppi")
_FAMILY_EXPERIMENT_METHODS = (*_MODEL_LOSS_BASED_METHODS, *_COVARIATE_ONLY_METHODS)
_PAIRWISE_EXPERIMENT_METHODS = (*_FAMILY_EXPERIMENT_METHODS, "ppi")

DEFAULT_PAIRWISE_DATASETS = (
    "heart_disease",
    "diabetes",
    "german_credit",
    "mushroom",
    "obesity",
    "wine_quality",
    "abalone",
    "california_housing",
    "concrete_strength",
    "diabetes_regression",
)
DATASET_TASK_TYPE = {
    "heart_disease": "classification",
    "diabetes": "classification",
    "german_credit": "classification",
    "mushroom": "classification",
    "obesity": "classification",
    "wine_quality": "regression",
    "abalone": "regression",
    "california_housing": "regression",
    "concrete_strength": "regression",
    "diabetes_regression": "regression",
}


def _regime_seed(base_seed: int, fold_idx: int, regime_name: str) -> int:
    """Deterministic per-(fold, regime) seed, stable across interpreter runs."""
    offset = zlib.crc32(regime_name.encode("utf-8")) % 10_000
    return base_seed + fold_idx + offset


def _validate_and_build_pool(
    full_architectures: List[Any],
    families: Sequence[str],
    family_universe: Sequence[str],
) -> Tuple[List[str], List[Any]]:
    """Validate a family list and select the matching architectures.

    Args:
        full_architectures: Canonical list of ``ModelConfig`` (called once
            per experiment so identity/name comparisons stay consistent).
        families: Requested model families for this regime.
        family_universe: The set of valid family names (``FAMILIES``).

    Returns:
        (deduplicated family list, list of architectures belonging to them)
    """
    unique_families = list(dict.fromkeys(families))
    unknown = set(unique_families) - set(family_universe)
    if unknown:
        raise ValueError(
            f"Unknown model family(ies) {sorted(unknown)}. Expected one of {list(family_universe)}."
        )
    pool = [a for a in full_architectures if a.family in unique_families]
    return unique_families, pool


def default_family_compositions(family_universe: Sequence[str]) -> Dict[str, List[str]]:
    """Build random-mixed and bidirectional LOFO regimes."""
    families = list(family_universe)
    compositions: Dict[str, List[str]] = {"random_mixed": list(families)}
    for family in families:
        compositions[f"lofo_{family}"] = [f for f in families if f != family]
    for family in families:
        compositions[f"lofo_eval({family})"] = list(families)
    return compositions


def _pool_regime_name(name: str, families: Sequence[str], family_universe: Sequence[str]) -> str:
    """Map the legacy family-list API to an explicit pool regime."""
    if name == "random_mixed":
        return "random_mixed"
    if name.startswith("lofo_eval(") and name.endswith(")"):
        return name
    if name.startswith("lofo_"):
        family = name[len("lofo_"):]
        if family not in family_universe:
            raise ValueError(f"Unknown LOFO family '{family}' in regime '{name}'.")
        return f"lofo_cal({family})"
    if name.endswith("_only"):
        family = name[:-len("_only")]
        if family not in family_universe:
            raise ValueError(f"Unknown family '{family}' in regime '{name}'.")
        return f"{family}_only"

    selected = list(dict.fromkeys(families))
    if set(selected) == set(family_universe):
        return "random_mixed"
    missing = set(family_universe) - set(selected)
    if len(missing) == 1 and len(selected) == len(family_universe) - 1:
        return f"lofo_cal({next(iter(missing))})"
    if len(selected) == 1:
        return f"{selected[0]}_only"
    return f"cal_families({','.join(selected)})"


def _run_regimes(
    runner: ExperimentRunner,
    regimes: Dict[str, Dict[str, Any]],
    n_folds: int,
    synth_size_multiplier: float,
    calib_test_ratio: float,
    calibration_methods: Sequence[str],
    random_state: int,
    fold_indices: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """Shared k-fold engine behind both public experiment functions.

    `regimes` maps a regime name -> {"families": [...], "M_calibration": int}.
    For each fold, one synthetic draw is reused across regimes. H_eval and
    H_cal are selected from separate architecture universes and validated
    before any architecture is trained.
    """
    calibration_methods = list(dict.fromkeys(calibration_methods))
    if not calibration_methods:
        raise ValueError("At least one calibration method is required.")
    unknown_methods = set(calibration_methods) - set(_FAMILY_EXPERIMENT_METHODS)
    if unknown_methods:
        raise ValueError(
            f"Unknown family-experiment method(s) {sorted(unknown_methods)}. "
            f"Supported methods: {list(_FAMILY_EXPERIMENT_METHODS)}."
        )
    model_loss_methods = [method for method in calibration_methods if method in _MODEL_LOSS_BASED_METHODS]
    covariate_methods = [method for method in calibration_methods if method in _COVARIATE_ONLY_METHODS]

    family_universe = runner.model_selector.FAMILIES
    u_eval, u_cal = runner._get_architecture_universes()
    primary_h_eval, _, _ = runner._build_model_pools(
        "random_mixed", 1, fold_idx=0
    )

    valid_regimes: Dict[str, Dict[str, Any]] = {}
    for name, spec in regimes.items():
        families = list(dict.fromkeys(spec["families"]))
        pool_regime = _pool_regime_name(name, families, family_universe)
        m_cal = spec["M_calibration"]
        if pool_regime == "random_mixed" or pool_regime.startswith("lofo_eval("):
            cal_families = list(family_universe)
        elif pool_regime.startswith("lofo_cal("):
            excluded = pool_regime[len("lofo_cal("):-1]
            cal_families = [family for family in family_universe if family != excluded]
        elif pool_regime.endswith("_only"):
            cal_families = [pool_regime[:-len("_only")]]
        else:
            cal_families = pool_regime[len("cal_families("):-1].split(",")
        pool_size = sum(a.family in cal_families for a in u_cal)
        if m_cal <= 0 or m_cal > pool_size:
            family_sizes = {
                family: sum(a.family == family for a in u_cal)
                for family in cal_families
            }
            raise ValueError(
                f"Regime '{name}' requests M_calibration={m_cal}, but its "
                f"U_cal pool has {pool_size} architectures by family: {family_sizes}."
            )
        valid_regimes[name] = {
            "families": families,
            "M_calibration": m_cal,
            "pool_regime": pool_regime,
            "n_h_cal_pool": pool_size,
            "pool_seed_name": spec.get("pool_seed_name", name),
        }

    if not valid_regimes:
        warnings.warn("No valid regimes to run; returning an empty DataFrame.")
        return pd.DataFrame()

    df = runner.data_loader.load_uci_dataset(runner.dataset_name)
    target_col = None
    for col in ["income", "target", "class"]:
        if col in df.columns:
            target_col = col
            break
    if target_col is None:
        target_col = df.columns[-1]
    X_full = df.drop(columns=[target_col]).copy()
    y_full = df[target_col].copy()

    if runner.task_type == "classification":
        kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        fold_iterator = list(kfold.split(X_full, y_full))
    else:
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        fold_iterator = list(kfold.split(X_full))

    calibrator_registry = runner._init_calibration_registry(calibration_methods)

    rows: List[Dict[str, Any]] = []

    selected_fold_indices: Optional[set[int]] = None
    if fold_indices is not None:
        selected_fold_indices = {int(index) for index in fold_indices}
        if any(index < 0 or index >= n_folds for index in selected_fold_indices):
            raise ValueError(
                f"fold_indices must be in [0, {n_folds - 1}] but got {sorted(selected_fold_indices)}."
            )
    for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
        if selected_fold_indices is not None and fold_idx not in selected_fold_indices:
            continue
        if runner.verbose:
            print(f"\n{'=' * 70}\nFOLD {fold_idx + 1}/{n_folds}\n{'=' * 70}")

        X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
        y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
        X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
        y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

        X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = runner.data_loader.prepare_data(
            X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=runner.task_type
        )

        if runner.task_type == "classification":
            X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                X_train_fold_proc, y_train_fold_proc,
                test_size=calib_test_ratio,
                random_state=random_state + fold_idx,
                stratify=y_train_fold_proc,
            )
        else:
            X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                X_train_fold_proc, y_train_fold_proc,
                test_size=calib_test_ratio,
                random_state=random_state + fold_idx,
            )

        # One synthetic draw per fold, shared by every regime (fixed generator).
        fold_generator = runner._train_generative_model_for_fold(
            X_train_fold_proc, y_train_fold_proc,
            use_cached_hyperparams=(runner._best_hyperparams is not None),
        )
        n_synth = int(len(X_test_proc) * synth_size_multiplier)
        X_synth, y_synth = fold_generator.generate(n_samples=n_synth)
        y_synth = y_synth.astype(int) if runner.task_type == "classification" else y_synth.astype(float)
        draw_hash = hashlib.sha256()
        draw_hash.update(f"{runner.dataset_name}:{runner.synth_method}:{random_state}:{fold_idx}".encode())
        draw_hash.update(pd.util.hash_pandas_object(X_synth, index=True).values.tobytes())
        draw_hash.update(pd.util.hash_pandas_object(pd.Series(y_synth), index=True).values.tobytes())
        synthetic_draw_id = draw_hash.hexdigest()

        # Cache trained models per architecture/role within this fold, since the
        # same architecture can appear in H_cal for one regime and H_eval for
        # another; training data differs by role (calib subset vs. full fold train).
        calib_model_cache: Dict[str, Any] = {}
        eval_model_cache: Dict[str, Any] = {}

        def _get_trained(
            config: Any,
            X: pd.DataFrame,
            y: pd.Series,
            cache: Dict[Any, Any],
            role: str,
            seed: int,
        ) -> Any:
            key = (config.stable_id, seed) if role == "calibration" else config.stable_id
            if key not in cache:
                role_seed = seed if role == "calibration" else runner.pool_config.eval_pool_seed
                cache[key] = runner._train_pool_model(config, X, y, role, fold_idx, role_seed)
            return cache[key]

        for method in covariate_methods:
            runner._fit_calibrator_for_method(
                method=method,
                calibrator=calibrator_registry[method],
                calibration_models=[],
                X_synth=X_synth,
                y_synth=y_synth,
                X_real_val=X_test_calib,
                y_real_val=y_test_calib,
            )

        for regime_name, regime in valid_regimes.items():
            m_cal = regime["M_calibration"]
            seed_name = regime.get("pool_seed_name", regime_name)
            pool_seed = _regime_seed(runner.pool_config.cal_seed, fold_idx, seed_name)
            h_eval_architectures, h_cal_architectures, pool_meta = runner._build_model_pools(
                regime["pool_regime"], m_cal, fold_idx,
                primary_h_eval=primary_h_eval,
                cal_seed=pool_seed,
            )

            h_cal_models = [
                _get_trained(cfg, X_train_calib, y_train_calib, calib_model_cache, "calibration", pool_seed)
                for cfg in h_cal_architectures
            ] if model_loss_methods else []

            for method in model_loss_methods:
                runner._fit_calibrator_for_method(
                    method=method,
                    calibrator=calibrator_registry[method],
                    calibration_models=h_cal_models,
                    X_synth=X_synth,
                    y_synth=y_synth,
                    X_real_val=X_test_calib,
                    y_real_val=y_test_calib,
                )

            h_eval_models = [
                _get_trained(cfg, X_train_fold_proc, y_train_fold_proc, eval_model_cache, "evaluation", pool_meta["eval_pool_seed"])
                for cfg in h_eval_architectures
            ]

            real_losses, synth_losses = [], []
            for model in h_eval_models:
                real_losses.append(runner.model_selector.evaluate_model(model, X_test_proc, y_test_proc)["loss"])
                synth_losses.append(runner.model_selector.evaluate_model(model, X_synth, y_synth)["loss"])

            real_losses = np.asarray(real_losses, dtype=float)
            synth_losses = np.asarray(synth_losses, dtype=float)
            uncalib_rho, _ = runner.ci_estimator.compute_spearman(real_losses, synth_losses)
            reg_u = EvaluationMetrics.reg_at_1(real_losses, synth_losses)
            calibration_families = (
                set(family_universe)
                if regime["pool_regime"] == "random_mixed"
                else {architecture.family for architecture in h_cal_architectures}
            )
            for method in calibration_methods:
                calibrator = calibrator_registry[method]
                calib_losses = np.asarray([
                    calibrator.evaluate_calibrated_loss(model, X_synth, y_synth)
                    for model in h_eval_models
                ], dtype=float)
                calib_rho, _ = runner.ci_estimator.compute_spearman(real_losses, calib_losses)
                weights = np.asarray(calibrator.compute_weights_for_samples(y_synth), dtype=float)
                reg_w = EvaluationMetrics.reg_at_1(real_losses, calib_losses)
                excess = EvaluationMetrics.excess_harm_gain(reg_w, reg_u)

                loss_matrix = getattr(calibrator, "loss_matrix", None)
                hcal_real_losses = getattr(calibrator, "real_losses", None)
                if loss_matrix is not None and hcal_real_losses is not None:
                    kappa = EvaluationMetrics.condition_number(loss_matrix)
                    rho_cal = EvaluationMetrics.calibration_spearman_correlation(
                        loss_matrix.mean(axis=0), hcal_real_losses
                    )["correlation"]
                else:
                    kappa, rho_cal = np.nan, np.nan

                family_slices = runner._family_metric_slices(
                    h_eval_architectures,
                    calibration_families,
                    real_losses,
                    synth_losses,
                    calib_losses,
                )
                trained_ids = set(pool_meta["h_eval_ids"])
                if model_loss_methods:
                    trained_ids.update(pool_meta["h_cal_ids"])

                rows.append({
                    "dataset": runner.dataset_name,
                    "generator": runner.synth_method,
                    "seed": random_state,
                    "regime": regime["pool_regime"],
                    "composition_name": regime_name,
                    "families": ",".join(regime["families"]),
                    "fold": fold_idx + 1,
                    "M_calibration": m_cal,
                    "n_h_cal_pool": regime["n_h_cal_pool"],
                    "n_h_eval": len(h_eval_architectures),
                    "h_eval_ids": pool_meta["h_eval_ids"],
                    "h_cal_ids": pool_meta["h_cal_ids"],
                    "trained_architecture_ids": sorted(trained_ids),
                    "excluded_family": pool_meta["excluded_family"],
                    "eval_pool_seed": pool_meta["eval_pool_seed"],
                    "cal_seed": pool_meta["cal_seed"],
                    "cv_seed": random_state,
                    "calibration_split_seed": random_state + fold_idx,
                    "architecture_universe_seed": pool_meta.get("architecture_universe_seed", RANDOM_SEED),
                    "global_random_seed": RANDOM_SEED,
                    "eval_training_seeds": {
                        architecture.stable_id: runner._pool_model_seed(
                            architecture, "evaluation", fold_idx, runner.pool_config.eval_pool_seed
                        )
                        for architecture in h_eval_architectures
                    },
                    "cal_training_seeds": {
                        architecture.stable_id: runner._pool_model_seed(
                            architecture, "calibration", fold_idx, pool_seed
                        )
                        for architecture in h_cal_architectures
                    } if model_loss_methods else {},
                    "pool_seed": pool_seed,
                    "synthetic_draw_id": synthetic_draw_id,
                    "generator_saw_calibration_holdout": True,
                    "family_metrics": family_slices,
                    "heldout_uncalibrated_spearman": family_slices["heldout"]["uncalibrated_spearman"],
                    "heldout_calibrated_spearman": family_slices["heldout"]["calibrated_spearman"],
                    "seen_uncalibrated_spearman": family_slices["seen"]["uncalibrated_spearman"],
                    "seen_calibrated_spearman": family_slices["seen"]["calibrated_spearman"],
                    "calibration_method": method,
                    "uncalibrated_spearman": uncalib_rho,
                    "calibrated_spearman": calib_rho,
                    "Reg@1_w": reg_w,
                    "Reg@1_u": reg_u,
                    "NormReg@1": EvaluationMetrics.norm_reg_at_1(real_losses, calib_losses, synth_losses),
                    "ExcessHarm": excess["excess_harm"],
                    "Gain": excess["gain"],
                    "ESS": EvaluationMetrics.effective_sample_size(weights),
                    "w_max": EvaluationMetrics.weight_max(weights),
                    "weight_entropy": EvaluationMetrics.weight_entropy(weights),
                    "condition_number": kappa,
                    "rho_cal": rho_cal,
                })

            if runner.verbose:
                selected_ids = set(pool_meta["h_eval_ids"]) | set(pool_meta["h_cal_ids"])
                trained_by_family = {
                    family: sum(a.stable_id in selected_ids and a.family == family for a in (*u_eval, *u_cal))
                    for family in family_universe
                }
                skipped_by_family = {
                    family: sum(a.stable_id not in selected_ids and a.family == family for a in (*u_eval, *u_cal))
                    for family in family_universe
                }
                print(f"   trained by family={trained_by_family}; skipped by family={skipped_by_family}")
                print(f"   [{regime_name}] methods={calibration_methods} M_cal={m_cal}")

    return pd.DataFrame(rows)


def run_family_composition_experiment(
    runner: ExperimentRunner,
    compositions: Optional[Dict[str, Sequence[str]]] = None,
    M_calibration: Optional[int] = None,
    n_folds: int = 5,
    synth_size_multiplier: float = 1.0,
    calib_test_ratio: float = 0.2,
    calibration_method: Optional[str] = None,
    random_state: int = CV_RANDOM_STATE,
    calibration_methods: Optional[Sequence[str]] = None,
    fold_indices: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """Measure how the family composition of H_cal affects calibration quality.

    For each named regime, a fixed-size H_eval is sampled from U_eval and
    ``M_calibration`` architectures are sampled from the constrained part of
    U_cal. Both pools are disjoint and share the same per-fold synthetic draw.

    Args:
        runner: A configured ``ExperimentRunner`` (dataset/synth_method/task_type
            already set; a pretrained generator may be loaded via
            ``runner.load_gan_model(...)`` beforehand to avoid retraining it).
        compositions: Mapping of regime name -> list of calibration families.
            Defaults to the modes configured in ``runner.pool_config``.
        M_calibration: Calibration pool size used for every composition.
            A regime with insufficient U_cal architectures raises ValueError.
        n_folds: Number of cross-validation folds.
        synth_size_multiplier: Multiplier for synthetic sample size relative
            to the fold's held-out test size.
        calib_test_ratio: Fraction of fold-train data held out for fitting
            the calibrator against real losses.
        calibration_method: Backward-compatible single-method selector.
        calibration_methods: Methods evaluated on the same fold split and
            synthetic draw. When supplied, do not also pass calibration_method.
        fold_indices: Optional 0-based subset of folds to execute. Useful for
            checkpointed resumes without changing the math protocol.
        random_state: Base seed for folds and calibration data splits.
            Architecture-pool seeds are controlled by ``runner.pool_config``.

    Returns:
        A tidy DataFrame with one row per (method, regime, fold), including
        calibrated/uncalibrated Spearman correlation, NormReg@1, ExcessHarm/
        Gain, and the WP3 deployment diagnostics (ESS, w_max, weight_entropy,
        condition_number, rho_cal).
    """
    M_calibration = runner.pool_config.M_calibration if M_calibration is None else M_calibration
    if compositions is None:
        family_universe = list(runner.model_selector.FAMILIES)
        compositions = {}
        for regime in runner.pool_config.regimes:
            if regime == "random_mixed" or regime.startswith("lofo_eval("):
                compositions[regime] = family_universe
            elif regime.startswith("lofo_cal("):
                excluded = regime[len("lofo_cal("):-1]
                compositions[f"lofo_{excluded}"] = [
                    family for family in family_universe if family != excluded
                ]
            elif regime.endswith("_only"):
                compositions[regime] = [regime[:-len("_only")]]
            elif regime.startswith("cal_families("):
                compositions[regime] = regime[len("cal_families("):-1].split(",")
            else:
                raise ValueError(f"Unknown configured pool regime '{regime}'.")

    regimes = {
        name: {"families": list(families), "M_calibration": M_calibration}
        for name, families in compositions.items()
    }

    if calibration_methods is not None and calibration_method is not None:
        raise ValueError("Pass calibration_methods or calibration_method, not both.")
    methods = (
        list(dict.fromkeys(calibration_methods))
        if calibration_methods is not None
        else [calibration_method or "alignment"]
    )
    if not methods:
        raise ValueError("calibration_methods must contain at least one method.")

    return _run_regimes(
        runner=runner,
        regimes=regimes,
        n_folds=n_folds,
        synth_size_multiplier=synth_size_multiplier,
        calib_test_ratio=calib_test_ratio,
        calibration_methods=methods,
        random_state=random_state,
        fold_indices=fold_indices,
    )


def run_mcal_sweep_experiment(
    runner: ExperimentRunner,
    M_calibration_values: Sequence[int],
    families: Optional[Sequence[str]] = None,
    n_folds: int = 5,
    synth_size_multiplier: float = 1.0,
    calib_test_ratio: float = 0.2,
    calibration_method: Optional[str] = None,
    random_state: int = CV_RANDOM_STATE,
    calibration_methods: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Measure how the SIZE of H_cal affects calibration quality.

    Fixes the family composition of H_cal (default: all families, i.e. a
    "random_mixed" pool) and varies ``M_calibration`` over
    ``M_calibration_values``. Every value shares the same per-fold synthetic
    draw for a fair comparison.

    Args:
        runner: A configured ``ExperimentRunner`` (see
            ``run_family_composition_experiment``).
        M_calibration_values: Calibration pool sizes to sweep over. Values
            that exceed the (family-restricted) pool size are skipped with a
            warning.
        families: Families H_cal is drawn from at every sweep point. Defaults
            to all of ``runner.model_selector.FAMILIES`` (random_mixed).
        n_folds: Number of cross-validation folds.
        synth_size_multiplier: Multiplier for synthetic sample size relative
            to the fold's held-out test size.
        calib_test_ratio: Fraction of fold-train data held out for fitting
            the calibrator against real losses.
        calibration_method: Backward-compatible single-method selector.
        calibration_methods: Methods to fit on the same fold draw and nested pools.
        random_state: Base random seed.

    Returns:
        A tidy DataFrame with one row per (M_calibration, fold); "regime" is the
        canonical pool regime, "composition_name" is ``f"M{m}"`` and
        "M_calibration" holds the integer sweep value for convenient plotting.
    """
    if families is None:
        families = list(runner.model_selector.FAMILIES)
    if calibration_methods is not None and calibration_method is not None:
        raise ValueError("Pass calibration_methods or calibration_method, not both.")
    methods = (
        list(dict.fromkeys(calibration_methods))
        if calibration_methods is not None
        else [calibration_method or "alignment"]
    )
    if not methods:
        raise ValueError("calibration_methods must contain at least one method.")

    pool_seed_name = (
        f"mcal_sweep:{runner.dataset_name}:{','.join(sorted(set(families)))}"
    )
    regimes = {
        f"M{m}": {
            "families": list(families),
            "M_calibration": m,
            "pool_seed_name": pool_seed_name,
        }
        for m in M_calibration_values
    }

    return _run_regimes(
        runner=runner,
        regimes=regimes,
        n_folds=n_folds,
        synth_size_multiplier=synth_size_multiplier,
        calib_test_ratio=calib_test_ratio,
        calibration_methods=methods,
        random_state=random_state,
    )


def run_loss_kmm_mcal_sweep_experiment(
    runner: ExperimentRunner,
    M_calibration_values: Sequence[int],
    families: Optional[Sequence[str]] = None,
    n_folds: int = 5,
    synth_size_multiplier: float = 1.0,
    calib_test_ratio: float = 0.2,
    random_state: int = CV_RANDOM_STATE,
    calibration_methods: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Compare KMM-alignment families (sum/joint/loss) across M_calibration."""
    methods = (
        list(dict.fromkeys(calibration_methods))
        if calibration_methods is not None
        else ["kmm_alignment_sum", "kmm_alignment_joint", "kmm_alignment_loss"]
    )
    return run_mcal_sweep_experiment(
        runner=runner,
        M_calibration_values=M_calibration_values,
        families=families,
        n_folds=n_folds,
        synth_size_multiplier=synth_size_multiplier,
        calib_test_ratio=calib_test_ratio,
        random_state=random_state,
        calibration_methods=methods,
    )


def _validate_pairwise_pool_size(
    u_eval: Sequence[Any],
    u_cal: Sequence[Any],
    families: Sequence[str],
    n_eval: int,
    m_calibration: int,
) -> None:
    for family in families:
        eval_count = sum(architecture.family == family for architecture in u_eval)
        cal_count = sum(architecture.family == family for architecture in u_cal)
        if eval_count < n_eval:
            raise ValueError(
                f"Family '{family}' has only {eval_count} eval architectures in U_eval, "
                f"but n_eval={n_eval} was requested."
            )
        if cal_count < m_calibration:
            raise ValueError(
                f"Family '{family}' has only {cal_count} calibration architectures in U_cal, "
                f"but M_calibration={m_calibration} was requested."
            )


def _run_pairwise_for_runner(
    runner: ExperimentRunner,
    seed: int,
    calibration_methods: Sequence[str],
    n_folds: int,
    synth_size_multiplier: float,
    calib_test_ratio: float,
) -> pd.DataFrame:
    methods = list(dict.fromkeys(calibration_methods))
    if not methods:
        raise ValueError("calibration_methods must contain at least one method.")
    unknown_methods = set(methods) - set(_PAIRWISE_EXPERIMENT_METHODS)
    if unknown_methods:
        raise ValueError(
            f"Unknown pairwise family method(s) {sorted(unknown_methods)}. "
            f"Supported methods: {list(_PAIRWISE_EXPERIMENT_METHODS)}."
        )

    model_loss_methods = [method for method in methods if method in _MODEL_LOSS_BASED_METHODS]
    covariate_methods = [method for method in methods if method in _COVARIATE_ONLY_METHODS]
    use_ppi = "ppi" in methods

    family_universe = list(runner.model_selector.FAMILIES)
    u_eval, u_cal = runner._get_architecture_universes()
    _validate_pairwise_pool_size(
        u_eval=u_eval,
        u_cal=u_cal,
        families=family_universe,
        n_eval=runner.pool_config.n_eval,
        m_calibration=runner.pool_config.M_calibration,
    )
    if runner.verbose:
        print(
            "Pairwise family interaction pool size: "
            f"n_eval={runner.pool_config.n_eval}, "
            f"M_calibration={runner.pool_config.M_calibration}."
        )

    df = runner.data_loader.load_uci_dataset(runner.dataset_name)
    target_col = None
    for col in ["income", "target", "class"]:
        if col in df.columns:
            target_col = col
            break
    if target_col is None:
        target_col = df.columns[-1]
    X_full = df.drop(columns=[target_col]).copy()
    y_full = df[target_col].copy()

    if runner.task_type == "classification":
        kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_iterator = list(kfold.split(X_full, y_full))
    else:
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_iterator = list(kfold.split(X_full))

    calibrator_registry = runner._init_calibration_registry(
        [method for method in methods if method != "ppi"]
    )
    ppi_calibrator = (
        PPICalibration(task_type=runner.task_type, loss_type=runner.loss_type, verbose=runner.verbose)
        if use_ppi else None
    )

    rows: List[Dict[str, Any]] = []

    for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
        X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
        y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
        X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
        y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

        X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = runner.data_loader.prepare_data(
            X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=runner.task_type
        )

        if runner.task_type == "classification":
            X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                X_train_fold_proc,
                y_train_fold_proc,
                test_size=calib_test_ratio,
                random_state=seed + fold_idx,
                stratify=y_train_fold_proc,
            )
        else:
            X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                X_train_fold_proc,
                y_train_fold_proc,
                test_size=calib_test_ratio,
                random_state=seed + fold_idx,
            )

        fold_generator = runner._train_generative_model_for_fold(
            X_train_fold_proc,
            y_train_fold_proc,
            use_cached_hyperparams=(runner._best_hyperparams is not None),
        )
        n_synth = int(len(X_test_proc) * synth_size_multiplier)
        X_synth, y_synth = fold_generator.generate(n_samples=n_synth)
        y_synth = y_synth.astype(int) if runner.task_type == "classification" else y_synth.astype(float)
        draw_hash = hashlib.sha256()
        draw_hash.update(f"{runner.dataset_name}:{runner.synth_method}:{seed}:{fold_idx}".encode())
        draw_hash.update(pd.util.hash_pandas_object(X_synth, index=True).values.tobytes())
        draw_hash.update(pd.util.hash_pandas_object(pd.Series(y_synth), index=True).values.tobytes())
        synthetic_draw_id = draw_hash.hexdigest()

        calib_model_cache: Dict[Any, Any] = {}
        eval_model_cache: Dict[Any, Any] = {}

        def _get_trained(
            config: Any,
            X: pd.DataFrame,
            y: pd.Series,
            cache: Dict[Any, Any],
            role: str,
            seed_value: int,
        ) -> Any:
            key = (config.stable_id, seed_value) if role == "calibration" else config.stable_id
            if key not in cache:
                role_seed = seed_value if role == "calibration" else runner.pool_config.eval_pool_seed
                cache[key] = runner._train_pool_model(config, X, y, role, fold_idx, role_seed)
            return cache[key]

        for method in covariate_methods:
            runner._fit_calibrator_for_method(
                method=method,
                calibrator=calibrator_registry[method],
                calibration_models=[],
                X_synth=X_synth,
                y_synth=y_synth,
                X_real_val=X_test_calib,
                y_real_val=y_test_calib,
            )

        for cal_family in family_universe:
            cal_regime = f"{cal_family}_only"
            cal_seed = _regime_seed(runner.pool_config.cal_seed, fold_idx, f"cal:{cal_family}")
            _, h_cal_architectures, cal_meta = build_pools(
                u_eval=u_eval,
                u_cal=u_cal,
                regime=cal_regime,
                n_eval=max(runner.pool_config.n_eval, len(family_universe)),
                m_cal=runner.pool_config.M_calibration,
                eval_pool_seed=runner.pool_config.eval_pool_seed,
                cal_seed=cal_seed,
                family_universe=family_universe,
            )

            h_cal_models = [
                _get_trained(cfg, X_train_calib, y_train_calib, calib_model_cache, "calibration", cal_seed)
                for cfg in h_cal_architectures
            ] if model_loss_methods else []

            for method in model_loss_methods:
                runner._fit_calibrator_for_method(
                    method=method,
                    calibrator=calibrator_registry[method],
                    calibration_models=h_cal_models,
                    X_synth=X_synth,
                    y_synth=y_synth,
                    X_real_val=X_test_calib,
                    y_real_val=y_test_calib,
                )

            for eval_family in family_universe:
                eval_regime = f"eval_only({eval_family})"
                eval_seed = _regime_seed(
                    runner.pool_config.eval_pool_seed, fold_idx, f"eval:{eval_family}"
                )
                h_eval_architectures, _, eval_meta = build_pools(
                    u_eval=u_eval,
                    u_cal=u_cal,
                    regime=eval_regime,
                    n_eval=runner.pool_config.n_eval,
                    m_cal=runner.pool_config.M_calibration,
                    eval_pool_seed=eval_seed,
                    cal_seed=runner.pool_config.cal_seed + fold_idx,
                    family_universe=family_universe,
                )

                h_eval_models = [
                    _get_trained(
                        cfg,
                        X_train_fold_proc,
                        y_train_fold_proc,
                        eval_model_cache,
                        "evaluation",
                        eval_seed,
                    )
                    for cfg in h_eval_architectures
                ]

                real_losses = np.asarray([
                    runner.model_selector.evaluate_model(model, X_test_proc, y_test_proc)["loss"]
                    for model in h_eval_models
                ], dtype=float)
                synth_losses = np.asarray([
                    runner.model_selector.evaluate_model(model, X_synth, y_synth)["loss"]
                    for model in h_eval_models
                ], dtype=float)
                uncalib_rho, uncalib_pvalue = runner.ci_estimator.compute_spearman(real_losses, synth_losses)
                compute_kendall = getattr(runner.ci_estimator, "compute_kendall", None)
                if callable(compute_kendall):
                    uncalib_kendall, uncalib_kendall_pvalue = compute_kendall(real_losses, synth_losses)
                else:
                    uncalib_kendall, uncalib_kendall_pvalue = np.nan, np.nan
                reg_u = EvaluationMetrics.reg_at_1(real_losses, synth_losses)

                for method in methods:
                    if method == "ppi":
                        calibrator = ppi_calibrator
                        assert calibrator is not None
                        calib_losses = np.asarray([
                            calibrator.evaluate_calibrated_loss(
                                model,
                                X_synth,
                                y_synth,
                                X_test_calib,
                                y_test_calib,
                                annotator_model=None,
                            )
                            for model in h_eval_models
                        ], dtype=float)
                        weights = np.full(len(X_synth), 1.0 / max(1, len(X_synth)))
                        kappa = np.nan
                        rho_cal = np.nan
                    else:
                        calibrator = calibrator_registry[method]
                        calib_losses = np.asarray([
                            calibrator.evaluate_calibrated_loss(model, X_synth, y_synth)
                            for model in h_eval_models
                        ], dtype=float)
                        weights = np.asarray(calibrator.compute_weights_for_samples(y_synth), dtype=float)
                        loss_matrix = getattr(calibrator, "loss_matrix", None)
                        hcal_real_losses = getattr(calibrator, "real_losses", None)
                        if loss_matrix is not None and hcal_real_losses is not None:
                            kappa = EvaluationMetrics.condition_number(loss_matrix)
                            rho_cal = EvaluationMetrics.calibration_spearman_correlation(
                                loss_matrix.mean(axis=0), hcal_real_losses
                            )["correlation"]
                        else:
                            kappa, rho_cal = np.nan, np.nan

                    calib_rho, calib_pvalue = runner.ci_estimator.compute_spearman(real_losses, calib_losses)
                    if callable(compute_kendall):
                        calib_kendall, calib_kendall_pvalue = compute_kendall(real_losses, calib_losses)
                    else:
                        calib_kendall, calib_kendall_pvalue = np.nan, np.nan
                    gain = calib_rho - uncalib_rho
                    reg_w = EvaluationMetrics.reg_at_1(real_losses, calib_losses)
                    norm_reg = EvaluationMetrics.norm_reg_at_1(real_losses, calib_losses, synth_losses)
                    harm = EvaluationMetrics.excess_harm_gain(reg_w, reg_u)
                    calib_risk_mae = EvaluationMetrics.calibrated_risk_mae(real_losses, calib_losses)
                    rank_analysis_uncalib = (
                        runner.metrics.compute_rank_preservation_with_guarantees(real_losses, synth_losses)
                        if len(real_losses) >= 3 and hasattr(runner.metrics, "compute_rank_preservation_with_guarantees")
                        else None
                    )
                    rank_analysis_calib = (
                        runner.metrics.compute_rank_preservation_with_guarantees(real_losses, calib_losses)
                        if len(real_losses) >= 3 and hasattr(runner.metrics, "compute_rank_preservation_with_guarantees")
                        else None
                    )
                    hcal_invariant = method in _PAIRWISE_HCAL_INVARIANT_METHODS
                    row = {
                        "dataset": runner.dataset_name,
                        "generator": runner.synth_method,
                        "seed": seed,
                        "fold": fold_idx + 1,
                        "calibration_method": method,
                        "calibration_family": cal_family,
                        "evaluation_family": eval_family,
                        "is_diagonal": cal_family == eval_family,
                        "hcal_invariant_method": hcal_invariant,
                        "invariance_note": (
                            "Method does not use H_cal; expected row-constant behaviour by calibration_family."
                            if hcal_invariant else ""
                        ),
                        "calibration_regime": cal_regime,
                        "evaluation_regime": eval_regime,
                        "regime": f"{cal_regime}|{eval_regime}",
                        "composition_name": f"{cal_family}->{eval_family}",
                        "families": f"{cal_family}->{eval_family}",
                        "M_calibration": runner.pool_config.M_calibration,
                        "n_h_eval": len(h_eval_architectures),
                        "n_h_cal_pool": sum(a.family == cal_family for a in u_cal),
                        "h_eval_ids": eval_meta["h_eval_ids"],
                        "h_cal_ids": cal_meta["h_cal_ids"],
                        "trained_architecture_ids": sorted(set(eval_meta["h_eval_ids"]) | set(cal_meta["h_cal_ids"])),
                        "excluded_family": None,
                        "eval_pool_seed": eval_meta["eval_pool_seed"],
                        "cal_seed": cal_meta["cal_seed"],
                        "pool_seed": cal_meta["cal_seed"],
                        "cv_seed": seed,
                        "calibration_split_seed": seed + fold_idx,
                        "architecture_universe_seed": runner.pool_config.universe_seed,
                        "global_random_seed": RANDOM_SEED,
                        "synthetic_draw_id": synthetic_draw_id,
                        "generator_saw_calibration_holdout": True,
                        "uncalibrated_real_losses": real_losses.tolist(),
                        "uncalibrated_synth_losses": synth_losses.tolist(),
                        "calibrated_synth_losses": calib_losses.tolist(),
                        "uncalibrated_spearman": uncalib_rho,
                        "uncalibrated_pvalue": uncalib_pvalue,
                        "uncalibrated_kendall": uncalib_kendall,
                        "uncalibrated_kendall_pvalue": uncalib_kendall_pvalue,
                        "calibrated_spearman": calib_rho,
                        "calibrated_pvalue": calib_pvalue,
                        "calibrated_kendall": calib_kendall,
                        "calibrated_kendall_pvalue": calib_kendall_pvalue,
                        "gain_spearman": gain,
                        "Reg@1_u": reg_u,
                        "Reg@1_w": reg_w,
                        "NormReg@1": norm_reg,
                        "ExcessHarm": harm["excess_harm"],
                        "Gain": harm["gain"],
                        "calibrated_risk_mae": calib_risk_mae,
                        "rank_analysis_uncalibrated": rank_analysis_uncalib,
                        "rank_analysis_calibrated": rank_analysis_calib,
                        "ESS": EvaluationMetrics.effective_sample_size(weights),
                        "w_max": EvaluationMetrics.weight_max(weights),
                        "weight_entropy": EvaluationMetrics.weight_entropy(weights),
                        "condition_number": kappa,
                        "rho_cal": rho_cal,
                    }
                    rows.append(row)

                if runner.verbose:
                    print(
                        f"[pairwise] fold={fold_idx + 1} cal={cal_family} eval={eval_family} "
                        f"n_eval={len(h_eval_architectures)} n_cal={len(h_cal_architectures)}"
                    )

    return pd.DataFrame(rows)


def summarize_pairwise_family_interactions(
    results: pd.DataFrame,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    random_state: int = CV_RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate pairwise family gains into cell-level and diagonal summaries."""
    if results.empty:
        return pd.DataFrame(), pd.DataFrame()
    required_columns = {
        "calibration_method", "calibration_family", "evaluation_family", "gain_spearman"
    }
    missing = required_columns - set(results.columns)
    if missing:
        raise ValueError(f"Missing required columns for summary: {sorted(missing)}")

    ci = ConfidenceIntervalEstimator(
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    cell_rows: List[Dict[str, Any]] = []
    grouped = results.groupby(["calibration_method", "calibration_family", "evaluation_family"], sort=True)
    for (method, cal_family, eval_family), frame in grouped:
        gains = frame["gain_spearman"].dropna().to_numpy(dtype=float)
        if len(gains) == 0:
            continue
        bootstrap = (
            ci.bootstrap_ci(gains, np.mean, method="percentile")
            if len(gains) >= 2
            else {"lower": gains[0], "upper": gains[0], "se": 0.0}
        )
        cell_rows.append({
            "calibration_method": method,
            "calibration_family": cal_family,
            "evaluation_family": eval_family,
            "n": int(len(gains)),
            "mean_gain": float(np.mean(gains)),
            "std_gain": float(np.std(gains, ddof=1)) if len(gains) > 1 else 0.0,
            "se_gain": float(np.std(gains, ddof=1) / np.sqrt(len(gains))) if len(gains) > 1 else 0.0,
            "ci_lower": float(bootstrap["lower"]),
            "ci_upper": float(bootstrap["upper"]),
            "zero_in_ci": bool(bootstrap["lower"] <= 0.0 <= bootstrap["upper"]),
        })
    cell_summary = pd.DataFrame(cell_rows)
    if cell_summary.empty:
        return cell_summary, pd.DataFrame()

    diag_rows: List[Dict[str, Any]] = []
    for method, method_frame in cell_summary.groupby("calibration_method", sort=True):
        diagonal = method_frame[method_frame["calibration_family"] == method_frame["evaluation_family"]]["mean_gain"]
        off_diagonal = method_frame[method_frame["calibration_family"] != method_frame["evaluation_family"]]["mean_gain"]
        diag_mean = float(diagonal.mean()) if len(diagonal) else np.nan
        off_mean = float(off_diagonal.mean()) if len(off_diagonal) else np.nan
        diag_rows.append({
            "calibration_method": method,
            "diag_mean_gain": diag_mean,
            "offdiag_mean_gain": off_mean,
            "diag_minus_offdiag": diag_mean - off_mean if np.isfinite(diag_mean) and np.isfinite(off_mean) else np.nan,
            "diag_cells": int(len(diagonal)),
            "offdiag_cells": int(len(off_diagonal)),
        })
    return cell_summary, pd.DataFrame(diag_rows)


def plot_pairwise_family_heatmaps(
    results: pd.DataFrame,
    output_dir: Path | str = DEFAULT_FIGURES_DIR,
    file_stem: str = "pairwise_family_gain",
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    random_state: int = CV_RANDOM_STATE,
    annotate_error: bool = True,
    error_metric: str = "std",
) -> Dict[str, Any]:
    """Plot one gain heatmap per calibration method with a shared color scale.

    Args:
        annotate_error: When True, add an uncertainty term per cell.
        error_metric: One of {"std", "se", "ci_halfwidth"}.
            - "std": mean ± standard deviation across fold/seed/dataset rows
            - "se": mean ± standard error
            - "ci_halfwidth": mean ± half-width of bootstrap CI
    """
    if error_metric not in {"std", "se", "ci_halfwidth"}:
        raise ValueError("error_metric must be one of {'std', 'se', 'ci_halfwidth'}.")
    cell_summary, diag_summary = summarize_pairwise_family_interactions(
        results=results,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    if cell_summary.empty:
        return {"cell_summary": cell_summary, "diag_summary": diag_summary, "figure_paths": {}}

    families = sorted(set(cell_summary["calibration_family"]) | set(cell_summary["evaluation_family"]))
    methods = sorted(cell_summary["calibration_method"].unique())
    vmax = max(float(np.nanmax(np.abs(cell_summary["mean_gain"].to_numpy(dtype=float)))), 1e-9)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    figure_paths: Dict[str, str] = {}

    for method in methods:
        frame = cell_summary[cell_summary["calibration_method"] == method]
        matrix = np.full((len(families), len(families)), np.nan)
        ci_mask = np.zeros((len(families), len(families)), dtype=bool)
        for row in frame.itertuples(index=False):
            cal_idx = families.index(row.calibration_family)
            eval_idx = families.index(row.evaluation_family)
            matrix[cal_idx, eval_idx] = row.mean_gain
            ci_mask[cal_idx, eval_idx] = bool(row.zero_in_ci)

        fig, ax = plt.subplots(figsize=(1.8 * len(families) + 2, 1.6 * len(families) + 2))
        image = ax.imshow(matrix, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(families)))
        ax.set_xticklabels(families, rotation=45, ha="right")
        ax.set_yticks(range(len(families)))
        ax.set_yticklabels(families)
        ax.set_xlabel("Семейство оценочных моделей (H_eval)")
        ax.set_ylabel("Семейство калибровочных моделей (H_cal)")
        ax.set_title(f"{method}: gain = Spearman_calibrated - Spearman_uncalibrated")

        for i in range(len(families)):
            for j in range(len(families)):
                value = matrix[i, j]
                if not np.isfinite(value):
                    text = "nan"
                else:
                    text = f"{value:.2f}"
                    cell_row = frame[
                        (frame["calibration_family"] == families[i])
                        & (frame["evaluation_family"] == families[j])
                    ]
                    if annotate_error and not cell_row.empty:
                        if error_metric == "std":
                            err = float(cell_row.iloc[0]["std_gain"])
                        elif error_metric == "se":
                            err = float(cell_row.iloc[0]["se_gain"])
                        else:
                            ci_low = float(cell_row.iloc[0]["ci_lower"])
                            ci_high = float(cell_row.iloc[0]["ci_upper"])
                            err = 0.5 * (ci_high - ci_low)
                        if np.isfinite(err):
                            text += f"\n±{err:.2f}"
                    if ci_mask[i, j]:
                        text += "\nns"
                ax.text(j, i, text, ha="center", va="center", fontsize=9, color="black")

        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("Mean gain")
        fig.tight_layout()
        figure_file = output_path / f"{file_stem}_{method}.png"
        fig.savefig(figure_file, dpi=200, bbox_inches="tight")
        plt.close(fig)
        figure_paths[method] = str(figure_file)

    return {
        "cell_summary": cell_summary,
        "diag_summary": diag_summary,
        "figure_paths": figure_paths,
    }


def run_pairwise_family_interaction_experiment(
    synth_method: str = "ctgan",
    datasets: Optional[Sequence[str]] = None,
    calibration_methods: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (CV_RANDOM_STATE,),
    n_folds: int = 5,
    n_eval: int = 25,
    m_calibration: int = 25,
    synth_size_multiplier: float = 1.0,
    calib_test_ratio: float = 0.2,
    runner_kwargs: Optional[Dict[str, Any]] = None,
    gan_model_dirs: Optional[Union[str, Mapping[str, str]]] = None,
    strict_gan_loading: bool = False,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    figures_stem: str = "pairwise_family_gain",
    artifacts_dir: Optional[Path | str] = None,
    artifact_stem: str = "pairwise_family_interactions",
    resume_artifacts: bool = True,
) -> Dict[str, Any]:
    """Run F×F pairwise family interactions across datasets/seeds/folds.

    Args:
        gan_model_dirs: Optional pretrained GAN location(s). Pass either:
            - one directory string used for every dataset, or
            - mapping dataset -> model directory.
            Each directory is passed to ``ExperimentRunner.load_gan_model``.
        strict_gan_loading: If True, raise when a dataset has no entry in
            ``gan_model_dirs``.
    """
    methods = (
        list(dict.fromkeys(calibration_methods))
        if calibration_methods is not None
        else list(_PAIRWISE_EXPERIMENT_METHODS)
    )
    if not methods:
        raise ValueError("calibration_methods must contain at least one method.")
    selected_datasets = list(datasets) if datasets is not None else list(DEFAULT_PAIRWISE_DATASETS)
    base_kwargs = dict(runner_kwargs or {})
    provided_pool_config = base_kwargs.pop("pool_config", None)
    all_rows: List[pd.DataFrame] = []

    def _resolve_gan_model_dir(dataset_name: str) -> Optional[str]:
        if gan_model_dirs is None:
            return None
        if isinstance(gan_model_dirs, str):
            return gan_model_dirs
        return gan_model_dirs.get(dataset_name)

    for dataset_name in selected_datasets:
        task_type = DATASET_TASK_TYPE.get(dataset_name)
        if task_type is None:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. Provide one of {list(DATASET_TASK_TYPE)} "
                "or extend DATASET_TASK_TYPE."
            )
        for seed in seeds:
            runner_kwargs_current = dict(base_kwargs)
            pool_config = provided_pool_config or PoolConfig(
                family_pool_size=25,
                n_eval=n_eval,
                M_calibration=m_calibration,
                universe_seed=RANDOM_SEED,
                eval_pool_seed=0,
                cal_seed=0,
                regimes=("random_mixed",),
            )
            runner = ExperimentRunner(
                dataset_name=dataset_name,
                synth_method=synth_method,
                task_type=task_type,
                pool_config=pool_config,
                **runner_kwargs_current,
            )
            model_dir = _resolve_gan_model_dir(dataset_name)
            if model_dir is not None:
                runner.load_gan_model(model_dir=model_dir, verbose=runner.verbose)
            elif strict_gan_loading:
                raise ValueError(
                    f"Missing pretrained GAN path for dataset '{dataset_name}' while strict_gan_loading=True."
                )
            fold_rows = _run_pairwise_for_runner(
                runner=runner,
                seed=seed,
                calibration_methods=methods,
                n_folds=n_folds,
                synth_size_multiplier=synth_size_multiplier,
                calib_test_ratio=calib_test_ratio,
            )
            all_rows.append(fold_rows)

    results = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    summary = plot_pairwise_family_heatmaps(
        results,
        output_dir=figures_dir,
        file_stem=figures_stem,
    )

    artifact_paths = None
    if artifacts_dir is not None and not results.empty:
        artifact_paths = write_experiment_artifacts(
            results=results,
            results_dir=artifacts_dir,
            stem=artifact_stem,
            config={
                "experiment": "pairwise_family_interaction",
                "synth_method": synth_method,
                "datasets": selected_datasets,
                "methods": methods,
                "seeds": list(seeds),
                "n_folds": n_folds,
                "n_eval": n_eval,
                "M_calibration": m_calibration,
                "synth_size_multiplier": synth_size_multiplier,
                "calib_test_ratio": calib_test_ratio,
                "gan_model_dirs": (
                    gan_model_dirs
                    if isinstance(gan_model_dirs, str)
                    else dict(gan_model_dirs or {})
                ),
                "strict_gan_loading": strict_gan_loading,
            },
            resume=resume_artifacts,
        )

    return {
        "results": results,
        "cell_summary": summary["cell_summary"],
        "diag_summary": summary["diag_summary"],
        "figure_paths": summary["figure_paths"],
        "artifacts": artifact_paths,
    }
