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
methods (alignment/constrained, bpr, and KMM-alignment) with covariate-only
density/KMM controls, which are fitted once per fold.
"""

import warnings
import hashlib
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from .metrics import EvaluationMetrics
from .runner import ExperimentRunner
from .utils import CV_RANDOM_STATE, RANDOM_SEED

# Only these calibration methods expose a per-sample loss matrix over H_cal,
# so only these are meaningfully affected by the family composition of H_cal.
_MODEL_LOSS_BASED_METHODS = (
    "alignment", "constrained", "bpr", "kmm_alignment_sum", "kmm_alignment_joint",
)
_COVARIATE_ONLY_METHODS = ("density", "kmm")
_FAMILY_EXPERIMENT_METHODS = (*_MODEL_LOSS_BASED_METHODS, *_COVARIATE_ONLY_METHODS)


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

    for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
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
