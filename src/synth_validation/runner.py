"""
Experiment Runner Module.

Main orchestration class for K-fold calibration experiments with synthetic data.
"""

import json
import hashlib
import pickle
import zlib
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors
from matplotlib.colors import TwoSlopeNorm

from .utils import CV_RANDOM_STATE, RANDOM_SEED
from .data_loader import DataLoader
from .generation import SyntheticDataGenerator
from .models import ModelSelectionFramework
from .pooling import PoolConfig, assert_disjoint_pools, build_pools
from .calibrator import EntropyBalancingCalibrator, KMMAlignmentCalibrator
from .confidence import ConfidenceIntervalEstimator
from .metrics import EvaluationMetrics
from .utility_decomposition import (
    feature_fidelity_proxy,
    relationship_estimation_proxy,
    model_specification_proxy,
    fit_weight_surrogate,
)
from .calibrator import (
    SyntheticDataCalibrator,
    SyntheticBPRCalibrator,
    SyntheticDensityCalibration,
    PPICalibration,
    SyntheticKMMCalibration,
)
from .shap_analizer import SHAPWeightsAnalyzer
from .kernel_registry import make_kernel, resolve_bandwidth
from sklearn.base import clone
from xgboost import XGBClassifier, XGBRegressor

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """
    Main orchestration class for K-fold calibration experiments.
    """

    def __init__(self, 
                 dataset_name: str,
                 synth_method: str = 'ctgan',
                 task_type: str = 'classification',
                 loss_type: Optional[str] = None,
                 lambda_reg: float = 0.1,
                 verbose: bool = True,
                 save_figures: bool = False,
                 figures_dir: str = None,
                 gan_cache_dir: str = 'gan_cache',
                 cl_type: str = 'straight',
                 regression_n_bins: int = 10,
                 bpr_eps: float = 0.0,
                 bpr_beta: float = 1.0,
                 bpr_lambda_reg: float = 0.5,
                 bpr_mu: float = 0.0,
                 bpr_tau: float = 1.0,
                 bpr_rho: float = 0.5,
                 density_method: str = 'xgboost',
                 density_xgb_n_estimators: int = 300,
                 density_xgb_max_depth: int = 6,
                 density_xgb_learning_rate: float = 0.1,
                 density_xgb_subsample: float = 1.0,
                 density_xgb_colsample_bytree: float = 1.0,
                 density_xgb_reg_lambda: float = 1.0,
                 density_xgb_reg_alpha: float = 0.0,
                 density_xgb_tree_method: str = 'hist',
                 density_xgb_n_jobs: int = -1,
                 density_random_state: Optional[int] = None,
                 kmm_kern: str = 'rbf',
                 kmm_B: float = 1000.0,
                 kmm_eps: Optional[float] = None,
                 kmm_sigma: Optional[float] = None,
                 kmm_max_real_ref: int = 2000,
                 kmm_max_synth_ref: int = 2000,
                 pool_config: Optional[PoolConfig] = None,
                 kmm_alignment_config: Optional[Dict[str, Any]] = None,
                 entropy_balancing_config: Optional[Dict[str, Any]] = None,
                 ) -> None:
        """
        Initialize experiment runner.
        
        Args:
            dataset_name: Name of dataset to load
            synth_method: Synthesis method ('ctgan', 'tvae', 'gaussian_copula', 'tabpfgen', 'tabddpm')
            task_type: 'classification' or 'regression'
            loss_type: Loss type for evaluation (auto-selected if None)
            lambda_reg: Regularization for calibration
            verbose: Print progress information
            save_figures: Whether to save generated figures
            figures_dir: Directory for saving figures
            gan_cache_dir: Directory for caching GAN models
            cl_type: Calibration type ('straight', 'per_class')
            regression_n_bins: Number of bins for regression calibration
            bpr_eps: Preference threshold for BPR calibration
            bpr_beta: Sigmoid temperature for BPR calibration
            bpr_lambda_reg: L2 regularization for BPR calibration
            bpr_mu: KL regularization strength for BPR calibration
            bpr_tau: Temperature parameter for BPR calibration
            bpr_rho: Regularization strength for the centric matrix
            density_method: Density ratio estimator ('xgboost')
            density_xgb_n_estimators: XGBoost number of trees
            density_xgb_max_depth: XGBoost max tree depth
            density_xgb_learning_rate: XGBoost learning rate
            density_xgb_subsample: XGBoost subsample ratio
            density_xgb_colsample_bytree: XGBoost colsample_bytree ratio
            density_xgb_reg_lambda: XGBoost L2 regularization
            density_xgb_reg_alpha: XGBoost L1 regularization
            density_xgb_tree_method: XGBoost tree method
            density_xgb_n_jobs: XGBoost parallel threads
            density_random_state: Random state for density classifier
        """
        self.dataset_name = dataset_name
        self.synth_method = synth_method
        self.task_type = task_type
        self.verbose = verbose
        self.save_figures = save_figures
        self.figures_dir = figures_dir
        self.gan_cache_dir = gan_cache_dir
        self.bpr_eps = bpr_eps
        self.bpr_beta = bpr_beta
        self.bpr_lambda_reg = bpr_lambda_reg
        self.bpr_mu = bpr_mu
        self.bpr_tau = bpr_tau
        self.bpr_rho = bpr_rho
        self.density_method = density_method
        self.density_xgb_n_estimators = density_xgb_n_estimators
        self.density_xgb_max_depth = density_xgb_max_depth
        self.density_xgb_learning_rate = density_xgb_learning_rate
        self.density_xgb_subsample = density_xgb_subsample
        self.density_xgb_colsample_bytree = density_xgb_colsample_bytree
        self.density_xgb_reg_lambda = density_xgb_reg_lambda
        self.density_xgb_reg_alpha = density_xgb_reg_alpha
        self.density_xgb_tree_method = density_xgb_tree_method
        self.density_xgb_n_jobs = density_xgb_n_jobs
        self.density_random_state = density_random_state
        self.pool_config = pool_config or PoolConfig()
        self.kmm_alignment_config = dict(kmm_alignment_config or {})
        self.entropy_balancing_config = dict(entropy_balancing_config or {})
        self._architecture_universes = None

        self._last_kmm_calibrator = None
        self.kmm_kern = kmm_kern
        self.kmm_B = kmm_B
        self.kmm_eps = kmm_eps
        self.kmm_sigma = kmm_sigma
        self.kmm_max_real_ref = kmm_max_real_ref
        self.kmm_max_synth_ref = kmm_max_synth_ref

        # Auto-select loss_type based on task
        if loss_type is None:
            loss_type = 'log_loss' if task_type == 'classification' else 'mae'
        self.loss_type = loss_type
        
        # Initialize components
        self.data_loader = DataLoader()
        self.model_selector = ModelSelectionFramework(
            task_type=task_type,
            loss_type=loss_type,
        )
        self.calibrator = SyntheticDataCalibrator(
            lambda_reg=lambda_reg,
            verbose=verbose,
            task_type=task_type,
            loss_type=loss_type,
            cl_type=cl_type,
            regression_n_bins=regression_n_bins
        )
        self.ci_estimator = ConfidenceIntervalEstimator()
        self.metrics = EvaluationMetrics()
        
        # State
        self._synthesizer = None
        self._synth_generator = None
        self._last_bpr_calibrator = None
        self._last_density_calibrator = None
        self._last_ppi_calibrator = None
        self._best_hyperparams = None
        self._synth_data_cached = None
        self._figure_counter = 0

        if self.save_figures:
            self._setup_figures_dir()
        
        # Results storage
        self.results = {}
        self.xreal = None
        self.yreal = None
        self.xsynth = None
        self.ysynth = None

    def _get_architecture_universes(self):
        """Return the runner's cached, disjoint architecture universes."""
        if self._architecture_universes is None:
            self._architecture_universes = self.model_selector.get_architecture_universes(
                family_pool_size=self.pool_config.family_pool_size,
                seed=self.pool_config.universe_seed,
            )
        return self._architecture_universes

    def _standard_pool_regime(self) -> str:
        """Return the single configured regime used by the standard k-fold paths."""
        regimes = self.pool_config.regimes
        if len(regimes) != 1:
            raise ValueError(
                "Standard runner experiments support exactly one pool regime; got "
                f"{list(regimes)}. Use the family_composition runners for several regimes."
            )
        return regimes[0]

    def _loss_sort_candidates(self, regime: str, m_cal: Optional[int]):
        """Return (M_calibration, candidates) for the loss-sort experiment.

        Loss-sort deliberately trains and scores every eligible U_cal candidate
        on the calibration split before choosing H_cal, so those unselected
        candidates are trained as well. They come only from U_cal and never
        overlap H_eval.
        """
        _, u_cal = self._get_architecture_universes()
        cal_families = self._calibration_families_for_regime(regime)
        candidates = [a for a in u_cal if a.family in cal_families]
        m_cal = self.pool_config.M_calibration if m_cal is None else m_cal
        if m_cal <= 0 or m_cal > len(candidates):
            family_sizes = {
                family: sum(a.family == family for a in candidates)
                for family in cal_families
            }
            raise ValueError(
                f"Loss-sort regime '{regime}' requests M_calibration={m_cal}, "
                f"but has {len(candidates)} eligible U_cal candidates by family: "
                f"{family_sizes}."
            )
        return m_cal, candidates

    def _calibration_families_for_regime(self, regime: str):
        """Return the U_cal families eligible under a pool regime."""
        families = list(self.model_selector.FAMILIES)
        if regime == "random_mixed" or regime.startswith("lofo_eval("):
            return families
        if regime.startswith("lofo_cal(") and regime.endswith(")"):
            excluded = regime[len("lofo_cal("):-1]
            if excluded not in families:
                raise ValueError(f"Unknown family '{excluded}' in regime '{regime}'.")
            return [family for family in families if family != excluded]
        if regime.endswith("_only"):
            selected = regime[:-len("_only")]
            if selected not in families:
                raise ValueError(f"Unknown family '{selected}' in regime '{regime}'.")
            return [selected]
        if regime.startswith("cal_families(") and regime.endswith(")"):
            selected = regime[len("cal_families("):-1].split(",")
            unknown = set(selected) - set(families)
            if unknown:
                raise ValueError(f"Unknown families in regime '{regime}': {sorted(unknown)}.")
            return list(dict.fromkeys(selected))
        raise ValueError(f"Unknown pool regime '{regime}'.")

    def _build_model_pools(
        self,
        regime: str,
        m_cal: Optional[int],
        fold_idx: int,
        primary_h_eval=None,
        eval_pool_seed: Optional[int] = None,
        cal_seed: Optional[int] = None,
    ):
        """Build a seeded pair of disjoint architecture pools for one fold."""
        u_eval, u_cal = self._get_architecture_universes()
        regime_offset = zlib.crc32(regime.encode("utf-8")) % 100_000
        effective_m_cal = self.pool_config.M_calibration if m_cal is None else m_cal
        base_eval_seed = self.pool_config.eval_pool_seed if eval_pool_seed is None else eval_pool_seed
        eval_seed = base_eval_seed + regime_offset if regime.startswith("lofo_eval(") else base_eval_seed
        effective_cal_seed = (
            self.pool_config.cal_seed + fold_idx + regime_offset
            if cal_seed is None else cal_seed
        )
        pools = build_pools(
            u_eval=u_eval,
            u_cal=u_cal,
            regime=regime,
            n_eval=self.pool_config.n_eval,
            m_cal=effective_m_cal,
            eval_pool_seed=eval_seed,
            cal_seed=effective_cal_seed,
            family_universe=self.model_selector.FAMILIES,
            primary_h_eval=primary_h_eval,
        )
        pools[2]["fold_idx"] = fold_idx
        pools[2]["architecture_universe_seed"] = self.pool_config.universe_seed
        pools[2]["cv_seed"] = CV_RANDOM_STATE
        pools[2]["calibration_split_seed"] = CV_RANDOM_STATE + fold_idx
        return pools

    def _pool_model_seed(self, config, role: str, fold_idx: int, seed_override: Optional[int] = None) -> int:
        """Derive a stable, role-specific estimator seed."""
        default_seed = self.pool_config.eval_pool_seed if role == "evaluation" else self.pool_config.cal_seed
        role_seed = default_seed if seed_override is None else seed_override
        seed_material = f"{role}:{fold_idx}:{config.stable_id}:{role_seed}"
        return int.from_bytes(hashlib.sha256(seed_material.encode("utf-8")).digest()[:4], "big")

    def _train_pool_model(
        self, config, X_train, y_train, role: str, fold_idx: int,
        seed_override: Optional[int] = None,
    ):
        """Train a fresh model with a deterministic role-specific seed."""
        seed = self._pool_model_seed(config, role, fold_idx, seed_override)
        return self.model_selector.train_model(config, X_train, y_train, random_seed=seed)

    def _family_metric_slices(
        self,
        architectures,
        calibration_families,
        real_losses,
        synth_losses,
        calibrated_losses,
    ):
        """Compute ranking and calibration metrics for seen and held-out families."""
        result = {}
        slices = {
            "heldout": [i for i, a in enumerate(architectures) if a.family not in calibration_families],
            "seen": [i for i, a in enumerate(architectures) if a.family in calibration_families],
        }
        for label, indices in slices.items():
            if not indices:
                result[label] = {
                    "n_eval": 0,
                    "uncalibrated_spearman": np.nan,
                    "calibrated_spearman": np.nan,
                    "Reg@1_w": np.nan,
                    "Reg@1_u": np.nan,
                    "NormReg@1": np.nan,
                    "Gain": np.nan,
                    "ExcessHarm": np.nan,
                    "rank_analysis_uncalibrated": None,
                    "rank_analysis_calibrated": None,
                }
                continue
            real = np.asarray(real_losses)[indices]
            synth = np.asarray(synth_losses)[indices]
            calibrated = np.asarray(calibrated_losses)[indices]
            regret_calibrated = EvaluationMetrics.reg_at_1(real, calibrated)
            regret_uncalibrated = EvaluationMetrics.reg_at_1(real, synth)
            excess = EvaluationMetrics.excess_harm_gain(regret_calibrated, regret_uncalibrated)
            result[label] = {
                "n_eval": len(indices),
                "uncalibrated_spearman": self.ci_estimator.compute_spearman(real, synth)[0],
                "calibrated_spearman": self.ci_estimator.compute_spearman(real, calibrated)[0],
                "Reg@1_w": regret_calibrated,
                "Reg@1_u": regret_uncalibrated,
                "NormReg@1": EvaluationMetrics.norm_reg_at_1(real, calibrated, synth),
                "Gain": excess["gain"],
                "ExcessHarm": excess["excess_harm"],
                "rank_analysis_uncalibrated": (
                    self.metrics.compute_rank_preservation_with_guarantees(real, synth)
                    if len(indices) >= 3 else None
                ),
                "rank_analysis_calibrated": (
                    self.metrics.compute_rank_preservation_with_guarantees(real, calibrated)
                    if len(indices) >= 3 else None
                ),
            }
        return result

    def _attach_pool_metadata(
        self,
        fold_result,
        pool_metadata,
        h_eval,
        h_cal,
        real_losses,
        synth_losses,
        calibrated_losses,
    ):
        """Attach reproducible pool identity and family-sliced metrics to a fold."""
        family_metrics = self._family_metric_slices(
            h_eval,
            (
                set(self.model_selector.FAMILIES)
                if pool_metadata["regime"] == "random_mixed"
                else {architecture.family for architecture in h_cal}
            ),
            real_losses,
            synth_losses,
            calibrated_losses,
        )
        fold_result.update({
            "regime": pool_metadata["regime"],
            "excluded_family": pool_metadata["excluded_family"],
            "h_eval_ids": pool_metadata["h_eval_ids"],
            "h_cal_ids": pool_metadata["h_cal_ids"],
            "trained_architecture_ids": sorted(
                set(pool_metadata["h_eval_ids"])
                | (set(pool_metadata["h_cal_ids"]) if pool_metadata.get("h_cal_trained", True) else set())
                | set(pool_metadata.get("extra_trained_cal_ids", []))
            ),
            "eval_pool_seed": pool_metadata["eval_pool_seed"],
            "cal_seed": pool_metadata["cal_seed"],
            "cv_seed": pool_metadata.get("cv_seed"),
            "calibration_split_seed": pool_metadata.get("calibration_split_seed"),
            "architecture_universe_seed": pool_metadata.get(
                "architecture_universe_seed", self.pool_config.universe_seed
            ),
            "global_random_seed": RANDOM_SEED,
            "eval_training_seeds": {
                architecture.stable_id: self._pool_model_seed(
                    architecture, "evaluation", pool_metadata.get("fold_idx", 0)
                )
                for architecture in h_eval
            },
            "cal_training_seeds": {
                architecture.stable_id: self._pool_model_seed(
                    architecture, "calibration", pool_metadata.get("fold_idx", 0)
                )
                for architecture in h_cal
            },
            "calibration_families": sorted({architecture.family for architecture in h_cal}),
            "family_metrics": family_metrics,
            "heldout_uncalibrated_spearman": family_metrics["heldout"]["uncalibrated_spearman"],
            "heldout_calibrated_spearman": family_metrics["heldout"]["calibrated_spearman"],
            "seen_uncalibrated_spearman": family_metrics["seen"]["uncalibrated_spearman"],
            "seen_calibrated_spearman": family_metrics["seen"]["calibrated_spearman"],
        })
        if "loss_sort_candidate_training_seeds" in pool_metadata:
            fold_result["loss_sort_candidate_ids"] = list(pool_metadata["loss_sort_candidate_training_seeds"])
            fold_result["loss_sort_candidate_training_seeds"] = pool_metadata[
                "loss_sort_candidate_training_seeds"
            ]
        if self.verbose:
            u_eval, u_cal = self._get_architecture_universes()
            trained_ids = set(fold_result["trained_architecture_ids"])
            trained_counts = {
                family: sum(a.family == family and a.stable_id in trained_ids for a in (*u_eval, *u_cal))
                for family in self.model_selector.FAMILIES
            }
            skipped_counts = {
                family: sum(a.family == family and a.stable_id not in trained_ids for a in (*u_eval, *u_cal))
                for family in self.model_selector.FAMILIES
            }
            print(f"   trained by family={trained_counts}; skipped by family={skipped_counts}")

    def _init_calibration_registry(self, calibration_methods: Sequence[str]) -> Dict[str, Any]:
        """
        Create (once) and return a registry of calibrator instances, one per
        requested calibration method, all sharing the same task_type/loss_type
        and the hyperparameters already stored on `self` from __init__.

        The registry is cached on `self._calibrator_registry` so that the same
        Calibrator instances are reused and refit across folds.
        """
        if isinstance(calibration_methods, str):
            calibration_methods = [calibration_methods]
        else:
            calibration_methods = list(calibration_methods)

        if not hasattr(self, "_calibrator_registry") or self._calibrator_registry is None:
            self._calibrator_registry = {}
        registry = self._calibrator_registry

        supported = {
            "alignment", "bpr", "density", "kmm", "entropy_balancing",
            "kmm_alignment_sum", "kmm_alignment_joint", "kmm_alignment_loss",
        }
        unknown = set(calibration_methods) - supported
        if unknown:
            raise ValueError(
                f"Unknown calibration method(s) {sorted(unknown)}. "
                f"Supported methods: {sorted(supported)}"
            )

        for method in calibration_methods:
            if method in registry:
                continue

            if method == "alignment":
                registry[method] = self.calibrator

            elif method == "bpr":
                registry[method] = SyntheticBPRCalibrator(
                    eps=self.bpr_eps,
                    beta=self.bpr_beta,
                    lambda_reg=self.bpr_lambda_reg,
                    mu=self.bpr_mu,
                    tau=self.bpr_tau,
                    rho=self.bpr_rho,
                    verbose=self.verbose,
                    task_type=self.task_type,
                    loss_type=self.loss_type,
                )

            elif method == "density":
                registry[method] = SyntheticDensityCalibration(
                    method=self.density_method,
                    xgb_n_estimators=self.density_xgb_n_estimators,
                    xgb_max_depth=self.density_xgb_max_depth,
                    xgb_learning_rate=self.density_xgb_learning_rate,
                    xgb_subsample=self.density_xgb_subsample,
                    xgb_colsample_bytree=self.density_xgb_colsample_bytree,
                    xgb_reg_lambda=self.density_xgb_reg_lambda,
                    xgb_reg_alpha=self.density_xgb_reg_alpha,
                    xgb_tree_method=self.density_xgb_tree_method,
                    xgb_n_jobs=self.density_xgb_n_jobs,
                    random_state=self.density_random_state,
                    verbose=self.verbose,
                    task_type=self.task_type,
                    loss_type=self.loss_type,
                )

            elif method in {"kmm_alignment_sum", "kmm_alignment_joint", "kmm_alignment_loss"}:
                registry[method] = KMMAlignmentCalibrator(
                    variant=method[len("kmm_alignment_"):],
                    config=getattr(self, "kmm_alignment_config", None),
                    verbose=self.verbose,
                    task_type=self.task_type,
                    loss_type=self.loss_type,
                )

            elif method == "kmm":
                registry[method] = SyntheticKMMCalibration(
                    kern=self.kmm_kern,
                    B=self.kmm_B,
                    eps=self.kmm_eps,
                    sigma=self.kmm_sigma,
                    max_real_ref=self.kmm_max_real_ref,
                    max_synth_ref=self.kmm_max_synth_ref,
                    verbose=self.verbose,
                    task_type=self.task_type,
                    loss_type=self.loss_type,
                )
            elif method == "entropy_balancing":
                registry[method] = EntropyBalancingCalibrator(
                    config=self.entropy_balancing_config,
                    verbose=self.verbose,
                    task_type=self.task_type,
                    loss_type=self.loss_type,
                )

        return registry

    def _fit_calibrator_for_method(
        self,
        method: str,
        calibrator: Any,
        calibration_models: List[Any],
        X_synth: pd.DataFrame,
        y_synth: pd.Series,
        X_real_val: pd.DataFrame,
        y_real_val: pd.Series,
    ) -> None:
        """
        Dispatch `.fit(...)` with the argument signature appropriate for the
        given calibration method, on IDENTICAL inputs (same M_train models,
        same X_synth/y_synth, same X_real_val/y_real_val) so that all methods
        use the same model and data inputs within a fold.
        """
        if method in (
            "alignment", "bpr", "entropy_balancing",
            "kmm_alignment_sum", "kmm_alignment_joint", "kmm_alignment_loss",
        ):
            calibrator.fit(
                calibration_models=calibration_models,
                X_synth=X_synth,
                y_synth=y_synth,
                X_real_val=X_real_val,
                y_real_val=y_real_val,
            )
        elif method in ("density", "kmm"):
            # These two methods calibrate purely on covariates (no model losses).
            calibrator.fit(X_real=X_real_val, X_synth=X_synth)
        else:
            raise ValueError(f"Unknown calibration method: {method}")
    
    def _setup_figures_dir(self):
        """Create figures directory with timestamp."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.figures_dir is None:
            self.figures_dir = f"./experiment_figures/{self.dataset_name}_{self.synth_method}_{timestamp}"
        Path(self.figures_dir).mkdir(parents=True, exist_ok=True)
        if self.verbose:
            print(f"Figures will be saved to: {self.figures_dir}")

    def _save_figure(self, fig, name: str, dpi: int = 150):
        """Save figure if save_figures is enabled."""
        if not self.save_figures:
            return
        self._figure_counter += 1
        filename = f"{self._figure_counter:02d}_{name}.pdf"
        filepath = Path(self.figures_dir) / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(filepath, dpi=dpi, format="pdf", bbox_inches='tight', facecolor='white')
        if self.verbose:
            print(f"Saved: {filepath}")

    @staticmethod
    def _as_numpy_2d(X: Any) -> np.ndarray:
        values = X.values if hasattr(X, "values") else np.asarray(X)
        arr = np.asarray(values, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}.")
        return arr

    @staticmethod
    def _as_numpy_1d(y: Optional[Any]) -> Optional[np.ndarray]:
        if y is None:
            return None
        values = y.values if hasattr(y, "values") else np.asarray(y)
        return np.asarray(values).reshape(-1)

    @staticmethod
    def _sample_indices(n_samples: int, threshold: int, rng: np.random.Generator) -> np.ndarray:
        if threshold <= 0 or n_samples <= threshold:
            return np.arange(n_samples, dtype=int)
        return np.sort(rng.choice(n_samples, size=threshold, replace=False))

    @staticmethod
    def _weighted_mmd_rbf(
        X_a: np.ndarray,
        X_b: np.ndarray,
        *,
        weights_a: Optional[np.ndarray] = None,
        weights_b: Optional[np.ndarray] = None,
        seed: int = RANDOM_SEED,
    ) -> float:
        if len(X_a) == 0 or len(X_b) == 0:
            raise ValueError("MMD requires non-empty arrays.")
        bw = resolve_bandwidth("reference_kmm", np.vstack([X_a, X_b]), seed=seed)
        kernel = make_kernel("rbf", bandwidth=bw)
        w_a = np.asarray(weights_a if weights_a is not None else np.full(len(X_a), 1.0 / len(X_a)), dtype=float)
        w_b = np.asarray(weights_b if weights_b is not None else np.full(len(X_b), 1.0 / len(X_b)), dtype=float)
        w_a = w_a / np.sum(w_a)
        w_b = w_b / np.sum(w_b)
        k_aa = kernel(X_a, X_a)
        k_bb = kernel(X_b, X_b)
        k_ab = kernel(X_a, X_b)
        return float(w_a @ k_aa @ w_a + w_b @ k_bb @ w_b - 2.0 * (w_a @ k_ab @ w_b))

    @staticmethod
    def _nearest_distance_and_correlation(X_query: np.ndarray, X_ref: np.ndarray, weights: np.ndarray) -> Dict[str, Any]:
        nbrs = NearestNeighbors(n_neighbors=1, metric="euclidean")
        nbrs.fit(X_ref)
        distances = nbrs.kneighbors(X_query, return_distance=True)[0].reshape(-1)
        if np.std(distances) > 0.0 and np.std(weights) > 0.0:
            corr = float(np.corrcoef(weights, distances)[0, 1])
        else:
            corr = float("nan")
        return {
            "mean_distance": float(np.mean(distances)),
            "median_distance": float(np.median(distances)),
            "weight_distance_corr": corr,
        }

    def _project_for_weight_plot(
        self,
        X_all: np.ndarray,
        projection_method: str,
        seed: int,
        *,
        trustworthiness_sample_size: int = 2000,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        method = self._resolve_projection_methods(projection_method)[0]
        notes: Dict[str, Any] = {"projection_method": method}
        if method == "pca":
            n_components = min(X_all.shape)
            projector = PCA(n_components=n_components)
            projected_all = projector.fit_transform(X_all)
            projected = projected_all[:, :2]
            explained_variance_ratio = projector.explained_variance_ratio_
            notes["explained_variance_ratio"] = explained_variance_ratio.tolist()
            notes["cumulative_explained_variance_ratio"] = np.cumsum(
                explained_variance_ratio
            ).tolist()
            notes["explained_variance_ratio_2d"] = float(explained_variance_ratio[:2].sum())
            return projected, notes
        if method == "tsne":
            pca_components = min(X_all.shape)
            pca_reference = PCA(n_components=pca_components)
            pca_reference.fit(X_all)
            pca_evr = pca_reference.explained_variance_ratio_
            notes["pca_reference_explained_variance_ratio"] = pca_evr.tolist()
            notes["pca_reference_cumulative_explained_variance_ratio"] = np.cumsum(
                pca_evr
            ).tolist()
            notes["pca_reference_explained_variance_ratio_2d"] = float(pca_evr[:2].sum())
            perplexity = float(min(30, max(1, len(X_all) - 1)))
            projector = TSNE(
                n_components=2,
                random_state=seed,
                init="pca",
                learning_rate="auto",
                perplexity=perplexity,
            )
            projected = projector.fit_transform(X_all)
            notes["projection_warning"] = (
                "t-SNE distances between far clusters are not quantitatively comparable."
            )
            rng = np.random.default_rng(seed)
            sample_size = min(trustworthiness_sample_size, len(X_all))
            idx = self._sample_indices(len(X_all), sample_size, rng)
            if sample_size >= 4:
                max_neighbors = max(1, sample_size // 2 - 1)
                notes["trustworthiness"] = float(
                    trustworthiness(X_all[idx], projected[idx], n_neighbors=min(10, max_neighbors))
                )
            return projected, notes
        if method == "umap":
            try:
                import umap
            except ImportError as exc:
                raise ValueError(
                    "UMAP requested but umap-learn is not installed in requirements.txt."
                ) from exc
            projector = umap.UMAP(n_components=2, random_state=seed)
            projected = projector.fit_transform(X_all)
            notes["projection_warning"] = (
                "UMAP distances between far clusters are not quantitatively comparable."
            )
            rng = np.random.default_rng(seed)
            sample_size = min(trustworthiness_sample_size, len(X_all))
            idx = self._sample_indices(len(X_all), sample_size, rng)
            if sample_size >= 4:
                max_neighbors = max(1, sample_size // 2 - 1)
                notes["trustworthiness"] = float(
                    trustworthiness(X_all[idx], projected[idx], n_neighbors=min(10, max_neighbors))
                )
            return projected, notes
        raise ValueError(
            "projection_method must be one of: 'pca', 'tsne', 't-sne', "
            "'umap' (the alias 'psa' is accepted for 'pca')."
        )

    @staticmethod
    def _resolve_projection_methods(
        projection_method: Union[str, Sequence[str]],
    ) -> List[str]:
        requested = (
            [projection_method]
            if isinstance(projection_method, str)
            else list(projection_method)
        )
        if not requested:
            raise ValueError("projection_method must contain at least one method.")

        aliases = {
            "pca": "pca",
            "psa": "pca",
            "tsne": "tsne",
            "t-sne": "tsne",
            "t_sne": "tsne",
            "umap": "umap",
        }
        supported = {"pca", "tsne", "umap"}
        resolved = []
        for item in requested:
            normalized = str(item).strip().lower()
            method = aliases.get(normalized)
            if method not in supported:
                raise ValueError(
                    f"Unknown projection method {item!r}. "
                    "Available methods: 'pca', 'tsne', 't-sne', 'umap'."
                )
            if method not in resolved:
                resolved.append(method)
        return resolved

    def plot_calibration_weight_projection(
        self,
        *,
        X_train_calib: Any,
        X_test_calib: Any,
        X_synth: Any,
        weights: np.ndarray,
        calibration_method: str,
        fold_number: int,
        projection_method: str = "pca",
        seed: int = RANDOM_SEED,
        sample_threshold: int = 5000,
        colour_by_class: bool = False,
        colour_by_y: bool = False,
        weight_scale: str = "log",
        y_train_calib: Optional[Any] = None,
        y_test_calib: Optional[Any] = None,
        y_synth: Optional[Any] = None,
        X_test_proc: Optional[Any] = None,
        y_test_proc: Optional[Any] = None,
        include_outer_test: bool = False,
        L_synth: Optional[np.ndarray] = None,
        L_real: Optional[np.ndarray] = None,
        include_density_panel: bool = False,
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """Project processed fold arrays and visualize calibrator weights.

        Examples:
            runner.run_kfold_calibration_experiment(
                plot_weight_projection=True,
                projection_method=["pca", "t-sne"],
                projection_folds=[1],
            )
        """
        projection_method = self._resolve_projection_methods(projection_method)[0]
        if weight_scale not in {"log", "linear"}:
            raise ValueError("weight_scale must be either 'log' or 'linear'.")
        X_train_arr = self._as_numpy_2d(X_train_calib)
        X_test_arr = self._as_numpy_2d(X_test_calib)
        X_synth_arr = self._as_numpy_2d(X_synth)
        weights_arr = np.asarray(weights, dtype=float).reshape(-1)
        if len(weights_arr) != len(X_synth_arr):
            raise ValueError(
                f"weights length ({len(weights_arr)}) must match X_synth rows ({len(X_synth_arr)})."
            )
        if np.any(weights_arr < 0):
            raise ValueError("weights must be non-negative.")
        if float(np.sum(weights_arr)) <= 0:
            raise ValueError("weights must have positive sum.")

        ratio = weights_arr * len(weights_arr)
        ratio_log = np.log10(np.clip(ratio, 1e-12, None))
        weight_colour_values = ratio_log if weight_scale == "log" else ratio
        ess = float(1.0 / np.sum(weights_arr ** 2))
        top_k = max(1, int(np.ceil(0.01 * len(weights_arr))))
        top_mass = float(np.sort(weights_arr)[-top_k:].sum())

        X_outer_arr = self._as_numpy_2d(X_test_proc) if include_outer_test and X_test_proc is not None else None
        blocks = [X_train_arr, X_test_arr, X_synth_arr] + ([X_outer_arr] if X_outer_arr is not None else [])
        block_sizes = [len(block) for block in blocks]
        X_all = np.vstack(blocks)
        projected, projection_notes = self._project_for_weight_plot(X_all, projection_method, seed)
        offsets = np.cumsum([0] + block_sizes)
        proj_train = projected[offsets[0]:offsets[1]]
        proj_test = projected[offsets[1]:offsets[2]]
        proj_synth = projected[offsets[2]:offsets[3]]
        proj_outer = projected[offsets[3]:offsets[4]] if X_outer_arr is not None else None

        rng = np.random.default_rng(seed)
        train_idx = self._sample_indices(len(proj_train), sample_threshold, rng)
        test_idx = self._sample_indices(len(proj_test), sample_threshold, rng)
        synth_idx = self._sample_indices(len(proj_synth), sample_threshold, rng)
        outer_idx = self._sample_indices(len(proj_outer), sample_threshold, rng) if proj_outer is not None else None

        n_panels = 5 if include_density_panel else 4
        fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5), constrained_layout=True)
        axes = np.asarray(axes).reshape(-1)

        ax0 = axes[0]
        ax1 = axes[1]
        ax2 = axes[2]
        ax3 = axes[3]
        mappable = None
        y_train = self._as_numpy_1d(y_train_calib)
        y_test = self._as_numpy_1d(y_test_calib)
        y_syn = self._as_numpy_1d(y_synth)

        if colour_by_class and self.task_type == "classification" and y_train is not None and y_test is not None:
            for cls in np.unique(y_train):
                cls_mask = y_train[train_idx] == cls
                ax0.scatter(proj_train[train_idx][cls_mask, 0], proj_train[train_idx][cls_mask, 1], s=10, label=f"class={cls}")
            for cls in np.unique(y_test):
                cls_mask = y_test[test_idx] == cls
                ax1.scatter(proj_test[test_idx][cls_mask, 0], proj_test[test_idx][cls_mask, 1], s=10, label=f"class={cls}")
        elif colour_by_y and self.task_type == "regression" and y_train is not None and y_test is not None:
            ax0.scatter(proj_train[train_idx, 0], proj_train[train_idx, 1], c=y_train[train_idx], cmap="viridis", s=10)
            ax1.scatter(proj_test[test_idx, 0], proj_test[test_idx, 1], c=y_test[test_idx], cmap="viridis", s=10)
        else:
            ax0.scatter(proj_train[train_idx, 0], proj_train[train_idx, 1], c="tab:blue", s=10)
            ax1.scatter(proj_test[test_idx, 0], proj_test[test_idx, 1], c="tab:orange", s=10)

        sort_idx = synth_idx[np.argsort(ratio[synth_idx])]
        if weight_scale == "log":
            vmax = max(float(np.max(np.abs(weight_colour_values[sort_idx]))), 1e-6)
            norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            colourbar_label = "log10(w_i * n_synth), center=0 (ratio=1)"
        else:
            vmax = max(float(np.max(weight_colour_values[sort_idx])), 1.0 + 1e-6)
            norm = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=vmax)
            colourbar_label = "w_i * n_synth, center=1"
        mappable = ax2.scatter(
            proj_synth[sort_idx, 0],
            proj_synth[sort_idx, 1],
            c=weight_colour_values[sort_idx],
            cmap="coolwarm",
            norm=norm,
            s=10,
        )

        ax3.scatter(proj_train[train_idx, 0], proj_train[train_idx, 1], edgecolors="gray", facecolors="none", s=14, linewidths=0.8)
        ax3.scatter(proj_test[test_idx, 0], proj_test[test_idx, 1], c="lightgray", s=8, alpha=0.6)
        ax3.scatter(
            proj_synth[sort_idx, 0],
            proj_synth[sort_idx, 1],
            c=weight_colour_values[sort_idx],
            cmap="coolwarm",
            norm=norm,
            s=10,
        )

        if proj_outer is not None and outer_idx is not None:
            ax3.scatter(
                proj_outer[outer_idx, 0],
                proj_outer[outer_idx, 1],
                edgecolors="black",
                facecolors="none",
                s=14,
                linewidths=0.6,
                alpha=0.25,
                label="outer test (not used in calibration)",
            )

        titles = [
            "Panel 1: train_calib (used for model/generator training)",
            "Panel 2: test_calib (used for calibration)",
            f"Panel 3: synth (color={colourbar_label})",
            "Panel 4: overlay",
        ]
        for axis, title in zip(axes[:4], titles):
            axis.set_title(title, fontsize=9)
            axis.set_xlabel("dim-1")
            axis.set_ylabel("dim-2")
        if mappable is not None:
            fig.colorbar(mappable, ax=axes[:4], shrink=0.8, pad=0.01, label=colourbar_label)

        if include_density_panel:
            density_ax = axes[4]
            density_ax.hist2d(proj_train[train_idx, 0], proj_train[train_idx, 1], bins=40, cmap="Greys", alpha=0.4)
            density_ax.hist2d(proj_test[test_idx, 0], proj_test[test_idx, 1], bins=40, cmap="Blues", alpha=0.2)
            density_ax.hist2d(proj_synth[synth_idx, 0], proj_synth[synth_idx, 1], bins=40, cmap="Reds", alpha=0.2)
            density_ax.set_title("Panel 5: 2D density proxy", fontsize=9)
            density_ax.set_xlabel("dim-1")
            density_ax.set_ylabel("dim-2")

        mins = np.min(projected, axis=0)
        maxs = np.max(projected, axis=0)
        pad = 0.05 * (maxs - mins + 1e-12)
        for axis in axes[:4]:
            axis.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
            axis.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
        if include_density_panel:
            density_ax.set_xlim(axes[0].get_xlim())
            density_ax.set_ylim(axes[0].get_ylim())

        summary: Dict[str, Any] = {
            "fold": int(fold_number),
            "calibration_method": calibration_method,
            "projection_method": projection_method.lower(),
            "weight_scale": weight_scale,
            "ess": ess,
            "ess_over_n": float(ess / len(weights_arr)),
            "top1pct_mass": top_mass,
            "max_weight": float(np.max(weights_arr)),
            "n_ratio_lt_0_1": int(np.sum(ratio < 0.1)),
            "n_ratio_gt_10": int(np.sum(ratio > 10.0)),
            "mmd_unweighted_synth_vs_test_calib": self._weighted_mmd_rbf(X_synth_arr, X_test_arr, seed=seed),
            "mmd_weighted_synth_vs_test_calib": self._weighted_mmd_rbf(
                X_synth_arr, X_test_arr, weights_a=weights_arr, seed=seed
            ),
            "distance_to_test_calib": self._nearest_distance_and_correlation(X_synth_arr, X_test_arr, weights_arr),
            "distance_to_train_calib": self._nearest_distance_and_correlation(X_synth_arr, X_train_arr, weights_arr),
            "projection_notes": projection_notes,
        }
        if L_synth is not None and L_real is not None:
            summary["loss_space_available"] = True
            summary["loss_space_shapes"] = {
                "L_synth": tuple(np.asarray(L_synth).shape),
                "L_real": tuple(np.asarray(L_real).shape),
            }
        else:
            summary["loss_space_available"] = False

        projection_note_bits = []
        if "explained_variance_ratio_2d" in projection_notes:
            projection_note_bits.append(
                f"PCA cumulative EVR (2D)={projection_notes['explained_variance_ratio_2d']:.3f}"
            )
        elif "pca_reference_explained_variance_ratio_2d" in projection_notes:
            projection_note_bits.append(
                "PCA reference cumulative EVR (2D)="
                f"{projection_notes['pca_reference_explained_variance_ratio_2d']:.3f}"
            )
        if "trustworthiness" in projection_notes:
            projection_note_bits.append(f"trustworthiness={projection_notes['trustworthiness']:.3f}")
        if "projection_warning" in projection_notes:
            projection_note_bits.append(projection_notes["projection_warning"])
        fig.suptitle(
            f"Fold {fold_number} | method={calibration_method} | projection={projection_method}"
            + (f"\n{' | '.join(projection_note_bits)}" if projection_note_bits else ""),
            fontsize=11,
        )
        self._save_figure(
            fig,
            f"weight_projection_{calibration_method}_{projection_method.lower()}_fold{fold_number:02d}",
        )
        logger.info(
            "Weight projection summary fold=%s method=%s ESS=%.2f ESS/n=%.3f max_w=%.4f",
            fold_number,
            calibration_method,
            summary["ess"],
            summary["ess_over_n"],
            summary["max_weight"],
        )
        return fig, summary

    @staticmethod
    def _resolve_projection_folds(total_folds: int, requested: Optional[Sequence[int]]) -> List[int]:
        if requested is None:
            return [1]
        resolved = sorted({int(item) for item in requested})
        for fold in resolved:
            if fold < 1 or fold > total_folds:
                raise ValueError(f"Requested fold {fold} is out of range [1, {total_folds}].")
        return resolved

    def _run_weight_projection_from_results(
        self,
        *,
        fold_results: List[Dict[str, Any]],
        projection_method: Union[str, Sequence[str]],
        projection_folds: Optional[Sequence[int]],
        include_outer_test: bool,
        seed: int,
        sample_threshold: int,
        colour_by_class: bool,
        colour_by_y: bool,
        weight_scale: str,
    ) -> Dict[str, Dict[str, Any]]:
        selected = self._resolve_projection_folds(len(fold_results), projection_folds)
        projection_methods = self._resolve_projection_methods(projection_method)
        multiple_projections = len(projection_methods) > 1
        summaries: Dict[str, Dict[str, Any]] = {}
        for fold_number in selected:
            fold_result = fold_results[fold_number - 1]
            payload = fold_result.get("weight_projection_payload")
            if payload is None:
                logger.warning(
                    "TODO: fold %s has no weight_projection_payload; rerun with plot_weight_projection=True.",
                    fold_number,
                )
                continue
            for method, method_data in fold_result["calibration_methods"].items():
                for selected_projection in projection_methods:
                    figure, summary = self.plot_calibration_weight_projection(
                        X_train_calib=payload["X_train_calib"],
                        X_test_calib=payload["X_test_calib"],
                        X_synth=payload["X_synth"],
                        weights=method_data["weights"],
                        calibration_method=method,
                        fold_number=fold_number,
                        projection_method=selected_projection,
                        seed=seed,
                        sample_threshold=sample_threshold,
                        colour_by_class=colour_by_class,
                        colour_by_y=colour_by_y,
                        weight_scale=weight_scale,
                        y_train_calib=payload["y_train_calib"],
                        y_test_calib=payload["y_test_calib"],
                        y_synth=payload["y_synth"],
                        X_test_proc=payload.get("X_test_proc"),
                        y_test_proc=payload.get("y_test_proc"),
                        include_outer_test=include_outer_test,
                        L_synth=method_data.get("loss_matrix"),
                        L_real=method_data.get("loss_matrix_real"),
                    )
                    plt.close(figure)
                    summary_key = f"fold{fold_number:02d}:{method}"
                    if multiple_projections:
                        summary_key += f":{selected_projection}"
                    summaries[summary_key] = summary
        return summaries

    def load_gan_model(self, model_dir: str, verbose: bool = True) -> 'ExperimentRunner':
        """Load a trained GAN model."""
        model_dir = Path(model_dir)
        
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        
        metadata_path = model_dir / "metadata.json"
        with open(metadata_path, 'r') as f:
            gan_metadata = json.load(f)
        
        self._best_hyperparams = gan_metadata.get('tune_info')

        if verbose:
            print(f"\nGAN LOADED: {gan_metadata.get('dataset', 'unknown')}")
            print(f"  Method: {gan_metadata.get('method', 'unknown')}")

        if self.synth_method != "tabddpm":
            model_path = model_dir / "synthesizer.pkl"
            with open(model_path, 'rb') as f:
                self._synthesizer = pickle.load(f)
        
        return self

    def save_gan_model(self, model_name: str, verbose: bool = True) -> str:
        """Save a trained GAN model."""
        if self._synthesizer is None:
            raise ValueError("No synthesizer available!")
        
        gan_dir = Path(self.gan_cache_dir)
        gan_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = gan_dir / f"{model_name}_{timestamp}"
        model_dir.mkdir(parents=True, exist_ok=True)
        
        metadata = {
            'dataset': self.dataset_name,
            'method': self.synth_method,
            'timestamp': timestamp,
            'tune_info': self._best_hyperparams
        }
        
        with open(model_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        if self.synth_method != "tabddpm":
            model_path = model_dir / "synthesizer.pkl"
            if hasattr(self._synthesizer, 'save'):
                self._synthesizer.save(str(model_path))
            else:
                with open(model_path, 'wb') as f:
                    pickle.dump(self._synthesizer, f)
        
        if verbose:
            print(f"Model saved: {model_dir}")
        
        return str(model_dir)

    def _train_generative_model_for_fold(self,
                                          X_train_calib: pd.DataFrame,
                                          y_train_calib: pd.Series,
                                          use_cached_hyperparams: bool = True) -> SyntheticDataGenerator:
        """Train generative model on fold data with fixed hyperparameters."""
        synth_generator = SyntheticDataGenerator(method=self.synth_method, task_type=self.task_type)
        
        if use_cached_hyperparams and self._best_hyperparams:
            synth_generator.best_hyperparams = self._best_hyperparams
            use_tuned = True
        else:
            use_tuned = False
        
        synth_generator.fit(
            X_train=X_train_calib,
            y_train=y_train_calib,
            X_val=None,
            y_val=None,
            tune_hyperparams=False,
            use_tuned_params=use_tuned,
            verbose=self.verbose
        )
        
        return synth_generator

    def analyze_weight_decomposition(
            self,
            weights: np.ndarray,
            X_synth: pd.DataFrame,
            y_synth: pd.Series,
            X_real: pd.DataFrame,
            y_real: pd.Series,
            eval_models: List[Any],
            oracle_real_preds: np.ndarray,
            oracle_synth_preds: np.ndarray,
            verbose: bool = True,
        ) -> Dict[str, Any]:
        
        r_hat = feature_fidelity_proxy(
            X_real=X_real,
            X_synth=X_synth,
        )

        eps_hat = relationship_estimation_proxy(
            X_synth=X_synth,
            y_synth=y_synth,
            X_real=X_real,
            y_real=y_real,
            task_type=self.task_type,
        )

        v_hat = model_specification_proxy(
            eval_models=eval_models,
            X_synth=X_synth,
            oracle_real_preds=oracle_real_preds,
            oracle_synth_preds=oracle_synth_preds,
            task_type=self.task_type,
        )

        surrogate, in_sample_r2, cv_r2, proxy_df, diagnostics = fit_weight_surrogate(
            w=weights,
            r_hat=r_hat,
            eps_hat=eps_hat,
            v_hat=v_hat,
            random_state=CV_RANDOM_STATE,
        )

        if verbose:
            print(f"\n  Surrogate in-sample R^2:  {in_sample_r2:.4f}")
            print(f"  Surrogate CV (honest) R^2: {cv_r2:.4f}")
            print(f"  Proxy summary:")
            print(f"    feature_fidelity        mean={r_hat.mean():.4f}  std={r_hat.std():.4f}")
            print(f"    relationship_estimation mean={eps_hat.mean():.4f}  std={eps_hat.std():.4f}")
            print(f"    model_specification     mean={v_hat.mean():.4f}  std={v_hat.std():.4f}")

        return {
            "in_sample_r2": in_sample_r2,
            "cv_r2": cv_r2,
            "proxy_df": proxy_df,
            "diagnostics": diagnostics,
            "surrogate": surrogate,
            "feature_fidelity": r_hat,
            "relationship_estimation": eps_hat,
            "model_specification": v_hat,
        }
    

    def run_kfold_calibration_experiment_perclass(self,
                                          n_folds: int = 5,
                                          M_calibration: Optional[int] = None,
                                          synth_size_multiplier: float = 1.0,
                                          calib_test_ratio: float = 0.2,
                                          tune_synthetic: bool = False,
                                          n_tune_trials: int = 40,
                                          analyze_shap: bool = True,
                                          shap_plot_types: List[str] = ["dot"],
                                          shap_max_display: int = 15) -> Dict:
        """
        Main experiment pipeline with K-fold cross-validation.
        
        Pipeline for each fold:

        1. Split data: D_train (fold train), D_test (fold test)
        2. Further split D_train -> D_train_calib, D_test_calib
        3. Fit preprocessing on D_train_calib, apply to D_test_calib and D_test
        4. Train generative model on D_train_calib (fixed hyperparams)
        5. Split all architectures -> M_train (calibration), M_test (evaluation)
        6. Train M_train and M_test models on D_train_calib
        7. Generate D_synth_test (size = len(D_test))
        8. Compute losses for M_train on D_test_calib, train calibrator
        9. For M_test: compute losses on D_test, D_synth (uncalibrated), D_synth (calibrated)
        10. Compute Spearman correlation for uncalibrated and calibrated rankings

        Args:
            n_folds: Number of cross-validation folds
            M_calibration: Number of models for calibration
            synth_size_multiplier: Multiplier for synthetic data size
            calib_test_ratio: Ratio of train data for calibration test
            tune_synthetic: Whether to tune GAN hyperparameters
            n_tune_trials: Number of Optuna trials for tuning
            analyze_shap: Whether to perform SHAP analysis
            shap_plot_types: SHAP plot types
            shap_max_display: Max features for SHAP plots
            
        Returns:
            Dictionary with comprehensive experiment results
        """
        # ============================================================
        # [1] LOAD RAW DATA
        # ============================================================
        if self.verbose:
            print("\n" + "="*80)
            print("K-FOLD CALIBRATION EXPERIMENT")
            print("="*80)
            print(f"\n[1/6] Loading dataset: {self.dataset_name}...")
        
        df = self.data_loader.load_uci_dataset(self.dataset_name)
        
        target_col = None
        for col in ['income', 'target', 'class']:
            if col in df.columns:
                target_col = col
                break
        if target_col is None:
            target_col = df.columns[-1]
        
        X_full = df.drop(columns=[target_col]).copy()
        y_full = df[target_col].copy()
        
        if self.verbose:
            print(f"   Samples: {len(X_full)}, Features: {X_full.shape[1]}")
        
        # ============================================================
        # [2] OPTIONAL: TUNE GAN ON REFERENCE SPLIT
        # ============================================================
        if tune_synthetic and self._synthesizer is None:
            if self.verbose:
                print(f"\n[2/6] Tuning GAN hyperparameters...")
            
            if self.task_type == 'classification':
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE, stratify=y_full
                )
            else:
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )
            
            X_ref_train_proc, _, y_ref_train_proc, _, _ = self.data_loader.prepare_data(
                X_ref_train, X_ref_test, y_ref_train, y_ref_test, task_type=self.task_type
            )

            if self.task_type == 'classification':
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, 
                    random_state=CV_RANDOM_STATE, stratify=y_ref_train_proc
                )
            else:
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )
            
            ref_generator = SyntheticDataGenerator(method=self.synth_method, task_type=self.task_type)
            ref_generator.fit(
                X_train=X_ref_train_proc,
                y_train=y_ref_train_proc,
                X_val=X_ref_val_proc,
                y_val=y_ref_val_proc,
                tune_hyperparams=True,
                n_trials=n_tune_trials,
                quality_metric='swd',
                verbose=self.verbose
            )
            
            self._best_hyperparams = ref_generator.best_hyperparams
            self._synthesizer = ref_generator.synthesizer
            self._synth_generator = ref_generator
            
            if self.verbose:
                print(f"   Best hyperparameters: {self._best_hyperparams}")
        else:
            if self.verbose:
                print(f"\n[2/6] Skipping GAN tuning")
        
        # ============================================================
        # [3] GET ALL MODEL ARCHITECTURES
        # ============================================================
        if self.verbose:
            print(f"\n[3/6] Setting up model architectures...")
        
        u_eval, u_cal = self._get_architecture_universes()
        n_total_models = len(u_eval) + len(u_cal)
        pool_regime = self._standard_pool_regime()
        _, _, initial_pool_meta = self._build_model_pools(pool_regime, M_calibration, fold_idx=0)
        M_calibration = initial_pool_meta["M_calibration"]
        
        if self.verbose:
            print(f"   Total: {n_total_models}, H_cal: {M_calibration}, H_eval: {self.pool_config.n_eval}")
        
        # ============================================================
        # [4] SETUP K-FOLD CROSS-VALIDATION
        # ============================================================
        if self.verbose:
            print(f"\n[4/6] Setting up {n_folds}-fold cross-validation...")
        
        if self.task_type == 'classification':
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full, y_full)
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full)
        
        fold_results = []
        all_uncalibrated_spearmans = []
        all_calibrated_spearmans = []
        
        # ============================================================
        # [5] RUN EXPERIMENT FOR EACH FOLD
        # ============================================================
        if self.verbose:
            print(f"\n[5/6] Running {n_folds}-fold experiment...")
        
        for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"FOLD {fold_idx + 1}/{n_folds}")
                print(f"{'='*70}")
            
            # Split data
            X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
            y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
            X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
            y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

            X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = self.data_loader.prepare_data(
                X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=self.task_type
            )

            if self.verbose:
                print(f"   D_train size: {len(X_train_fold_proc)}")
                print(f"   D_test size: {len(X_test_proc)}")
            
            # Split for calibration
            if self.task_type == 'classification':
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx,
                    stratify=y_train_fold_proc
                )
            else:
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx
                )
            
            # Build role-disjoint architecture pools for this fold.
            architectures_M_test, architectures_M_train, pool_meta = self._build_model_pools(
                pool_regime, M_calibration, fold_idx
            )

            m_train_names = [a.name for a in architectures_M_train]
            m_test_names = [a.name for a in architectures_M_test]
            
            if self.verbose:
                print(f"   M_train models: {m_train_names[:3]}... ({len(m_train_names)} total)")
                print(f"   M_test models: {m_test_names[:3]}... ({len(m_test_names)} total)")
            
            # Train generative model
            if self.verbose:
                print(f"   Training {self.synth_method}...")
            
            fold_generator = self._train_generative_model_for_fold(
                X_train_fold_proc, y_train_fold_proc,
                use_cached_hyperparams=(self._best_hyperparams is not None)
            )
            
            # Generate synthetic data
            n_synth = int(len(X_test_proc) * synth_size_multiplier)
            X_synth, y_synth = fold_generator.generate(n_samples=n_synth)
            
            if self.task_type == 'classification':
                y_synth = y_synth.astype(int)
            else:
                y_synth = y_synth.astype(float)
            
            # Train M_train models
            trained_m_train_models = []
            for config in architectures_M_train:
                model = self._train_pool_model(config, X_train_calib, y_train_calib, "calibration", fold_idx)
                trained_m_train_models.append(model)
            
            # Fit calibrator
            self.calibrator.fit(
                calibration_models=trained_m_train_models,
                X_synth=X_synth,
                y_synth=y_synth,
                X_real_val=X_test_calib,
                y_real_val=y_test_calib
            )
            
            # Train M_test models
            trained_m_test_models = []
            for config in architectures_M_test:
                model = self._train_pool_model(config, X_train_fold_proc, y_train_fold_proc, "evaluation", fold_idx)
                trained_m_test_models.append(model)
            
            # Compute losses
            fold_real_losses = []
            fold_synth_losses = []
            fold_calib_losses = []
            fold_model_names = []

            fold_per_sample_real = []
            fold_per_sample_synth = []
            fold_per_sample_calib = []

            for config, model in zip(architectures_M_test, trained_m_test_models):
                real_eval = self.model_selector.evaluate_model(model, X_test_proc, y_test_proc)
                synth_eval = self.model_selector.evaluate_model(model, X_synth, y_synth)
                calib_loss = self.calibrator.evaluate_calibrated_loss(model, X_synth, y_synth)
                
                fold_real_losses.append(real_eval['loss'])
                fold_synth_losses.append(synth_eval['loss'])
                fold_calib_losses.append(calib_loss)
                fold_model_names.append(config.name)

                per_sample_real = self.calibrator._compute_sample_losses(model, X_test_proc, y_test_proc)
                per_sample_synth = self.calibrator._compute_sample_losses(model, X_synth, y_synth)
                per_sample_calib = per_sample_synth * self.calibrator.weights * n_synth

                fold_per_sample_real.append(per_sample_real)
                fold_per_sample_synth.append(per_sample_synth)
                fold_per_sample_calib.append(per_sample_calib)
            
            fold_real_losses = np.array(fold_real_losses)
            fold_synth_losses = np.array(fold_synth_losses)
            fold_calib_losses = np.array(fold_calib_losses)
            
            # Compute correlations
            uncalib_spearman, uncalib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_synth_losses
            )
            calib_spearman, calib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_calib_losses
            )
            
            all_uncalibrated_spearmans.append(uncalib_spearman)
            all_calibrated_spearmans.append(calib_spearman)

                        # Rank preservation analysis
            rank_analysis_uncalib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_synth_losses
            )
            rank_analysis_calib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_calib_losses
            )
            
            # Store fold results
            fold_result = {
                'fold': fold_idx + 1,
                'n_train_calib': len(X_train_calib),
                'n_test_calib': len(X_test_calib),
                'n_test': len(X_test_proc),
                'n_synth': n_synth,
                'm_train_architectures': m_train_names,
                'm_test_architectures': m_test_names,
                'real_losses': fold_real_losses,
                'synth_losses': fold_synth_losses,
                'calibrated_synth_losses': fold_calib_losses,
                'uncalibrated_spearman': uncalib_spearman,
                'uncalibrated_pvalue': uncalib_pvalue,
                'calibrated_spearman': calib_spearman,
                'calibrated_pvalue': calib_pvalue,
                'rank_analysis_uncalibrated': rank_analysis_uncalib,
                'rank_analysis_calibrated': rank_analysis_calib,
                'model_names': fold_model_names,
                'per_sample_real_losses': fold_per_sample_real,
                'per_sample_synth_losses': fold_per_sample_synth,
                'per_sample_calibrated_losses': fold_per_sample_calib,
                'weights': self.calibrator.compute_weights_for_samples(y_synth)
            }
            self._attach_pool_metadata(
                fold_result, pool_meta, architectures_M_test, architectures_M_train,
                fold_real_losses, fold_synth_losses, fold_calib_losses,
            )
            fold_results.append(fold_result)
            
            if self.verbose:
                print(f"\n   Uncalibrated ρ: {uncalib_spearman:.3f}")
                print(f"   Calibrated ρ:   {calib_spearman:.3f} ({calib_spearman - uncalib_spearman:+.3f})")
        
        # ============================================================
        # [6] AGGREGATE RESULTS
        # ============================================================
        if self.verbose:
            print(f"\n[6/6] Computing aggregate statistics...")
        
        uncalib_stats = self.ci_estimator.aggregate_ci_from_samples(all_uncalibrated_spearmans)
        calib_stats = self.ci_estimator.aggregate_ci_from_samples(all_calibrated_spearmans)
        
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"AGGREGATE RESULTS ({n_folds} folds)")
            print(f"{'='*80}")
            print(f"Uncalibrated: {uncalib_stats['mean']:.3f} ± {uncalib_stats['std']:.3f}")
            print(f"  95% CI: [{uncalib_stats['ci_lower']:.3f}, {uncalib_stats['ci_upper']:.3f}]")
            print(f"Calibrated:   {calib_stats['mean']:.3f} ± {calib_stats['std']:.3f}")
            print(f"  95% CI: [{calib_stats['ci_lower']:.3f}, {calib_stats['ci_upper']:.3f}]")
        
        # Cache data
        self.xreal = X_test_proc
        self.yreal = y_test_proc
        self.xsynth = X_synth
        self.ysynth = y_synth
        self._synth_data_cached = (X_synth, y_synth)

        if self._synthesizer is None and fold_generator is not None:
            # Store the underlying synthesizer for SDK methods (CTGAN, TVAE, GaussianCopula)
            if hasattr(fold_generator, 'synthesizer') and fold_generator.synthesizer is not None:
                self._synthesizer = fold_generator.synthesizer
            # For TabPFGen, store the generator itself
            elif hasattr(fold_generator, '_tabpfgen') and fold_generator._tabpfgen is not None:
                self._synthesizer = fold_generator
            # For TabDDPM, store the plugin
            elif hasattr(fold_generator, '_tabddpm_plugin') and fold_generator._tabddpm_plugin is not None:
                self._synthesizer = fold_generator
            else:
                # Fallback: store the whole generator
                self._synthesizer = fold_generator
            self._synth_generator = fold_generator
        
        # SHAP analysis
        shap_analyzer = None
        if analyze_shap and self._synth_data_cached is not None:
            calibration_weights = self.calibrator.compute_weights_for_samples(y_synth)
            
            if calibration_weights is not None and len(calibration_weights) > 0:

                y_real_values = y_test_proc.values if hasattr(y_test_proc, 'values') else np.array(y_test_proc)
                
                shap_analyzer = self.analyze_calibration_weights_with_shap(
                    X_synth=X_synth,
                    y_synth=y_synth,
                    calibration_weights=calibration_weights,
                    X_real=X_test_proc,
                    y_real=y_real_values,
                    plot_types=shap_plot_types,
                    max_display=shap_max_display,
                    verbose=self.verbose
                )

        # Store results
        self.results = {
            'dataset': self.dataset_name,
            'synth_method': self.synth_method,
            'task_type': self.task_type,
            'n_folds': n_folds,
            'M_calibration': M_calibration,
            'n_evaluation_models': self.pool_config.n_eval,
            'fold_results': fold_results,
            'iteration_results': fold_results,  # Backward compatibility
            'uncalibrated_stats': uncalib_stats,
            'calibrated_stats': calib_stats,
            'uncalibrated_spearmans': all_uncalibrated_spearmans,
            'calibrated_spearmans': all_calibrated_spearmans,
            'shap_analyzer': shap_analyzer
        }
        
        if self.verbose:
            print(f"\n{'='*80}")
            print("EXPERIMENT COMPLETE!")
            print(f"{'='*80}")
        
        return self.results
    
    def run_kfold_calibration_experiment(self,
                                              n_folds: int = 5,
                                              M_calibration: Optional[int] = None,
                                              synth_size_multiplier: float = 1.0,
                                              calib_test_ratio: float = 0.2,
                                              tune_synthetic: bool = False,
                                              n_tune_trials: int = 40,
                                              analyze_shap: bool = True,
                                              shap_plot_types: List[str] = ["dot"],
                                              shap_max_display: int = 15,
                                              calibration_methods: Optional[Sequence[str]] = None,
                                              plot_weight_projection: bool = False,
                                              projection_method: Union[str, Sequence[str]] = "pca",
                                              projection_folds: Optional[Sequence[int]] = None,
                                              projection_include_outer_test: bool = False,
                                              projection_sample_threshold: int = 5000,
                                              projection_seed: int = RANDOM_SEED,
                                              projection_colour_by_class: bool = False,
                                              projection_colour_by_y: bool = False,
                                              projection_weight_scale: str = "log") -> Dict:
        """
        Main experiment pipeline with K-fold cross-validation.

        Pipeline for each fold:

        1. Split data: D_train (fold train), D_test (fold test)
        2. Further split D_train -> D_train_calib, D_test_calib
        3. Fit preprocessing on D_train_calib, apply to D_test_calib and D_test
        4. Train generative model on D_train_calib (fixed hyperparams)
        5. Split all architectures -> M_train (calibration), M_test (evaluation)
        6. Train M_train and M_test models on D_train_calib
        7. Generate D_synth_test (size = len(D_test))
        8. For EVERY calibration method in `calibration_methods`, fit a
            calibrator on the SAME M_train models / D_synth / D_test_calib and
            compute its own weight vector over D_synth.
        9. For M_test: compute losses on D_test, D_synth (uncalibrated), and
            D_synth (calibrated) UNDER EACH calibration method.
        10. Compute all reported ranking metrics against D_test (the outer
            evaluation set) for uncalibrated and each calibrated ranking.

        Args:
            n_folds: Number of cross-validation folds
            M_calibration: Number of models for calibration
            synth_size_multiplier: Multiplier for synthetic data size
            calib_test_ratio: Ratio of train data for calibration test
            tune_synthetic: Whether to tune GAN hyperparameters
            n_tune_trials: Number of Optuna trials for tuning
            analyze_shap: Whether to perform SHAP analysis
            shap_plot_types: SHAP plot types
            shap_max_display: Max features for SHAP plots
            calibration_methods: Which calibration methods to fit and compare
                in this single run. Subset of {"alignment", "bpr", "density",
                "kmm", "entropy_balancing", "kmm_alignment_sum",
                "kmm_alignment_joint", "kmm_alignment_loss"}.
                Defaults to all four baseline methods. All methods reuse exactly the
                same M_train models, D_synth and D_test_calib within a fold,
                so their resulting weight vectors are directly comparable.
                (PPI is intentionally excluded here: it estimates a scalar
                risk via cross-fitting rather than a per-sample weight vector,
                so it is not compatible with this "same-samples/same-models,
                per-method weights" comparison and is exposed elsewhere.)
            plot_weight_projection: If True, run projection plots once after all folds.
            projection_method: Projection method or methods for visualization.
                Supports 'pca', 'tsne'/'t-sne', and 'umap'; 'psa' is accepted
                as an alias for 'pca'. A sequence creates one plot per method.
            projection_folds: 1-based folds to visualize (default: first fold only).
            projection_include_outer_test: Include outer test fold points as reference-only contour.
            projection_sample_threshold: Max plotted points per group (full metrics still use full arrays).
            projection_seed: Seed for local projection/subsampling RNG.
            projection_colour_by_class: If classification, split train/test markers by class.
            projection_colour_by_y: If regression, color train/test markers by target y.
            projection_weight_scale: Weight color scale in the projection: "log" or "linear".

        Returns:
            Dictionary with comprehensive experiment results, including a
            per-method breakdown under `results['calibration_methods']` and
            backward-compatible top-level fields mirroring the FIRST method
            in `calibration_methods` (default: "alignment").
        """
        if calibration_methods is None:
            calibration_methods = ["alignment", "bpr", "density", "kmm"]
        elif isinstance(calibration_methods, str):
            calibration_methods = [calibration_methods]
        else:
            calibration_methods = list(calibration_methods)

        if len(calibration_methods) == 0:
            raise ValueError("calibration_methods must contain at least one method.")
        primary_method = calibration_methods[0]

        # ============================================================
        # [1] LOAD RAW DATA
        # ============================================================
        if self.verbose:
            print("\n" + "="*80)
            print("K-FOLD CALIBRATION EXPERIMENT")
            print("="*80)
            print(f"\n[1/6] Loading dataset: {self.dataset_name}...")
            print(f"   Calibration methods to fit this run: {calibration_methods}")

        df = self.data_loader.load_uci_dataset(self.dataset_name)

        target_col = None
        for col in ['income', 'target', 'class']:
            if col in df.columns:
                target_col = col
                break
        if target_col is None:
            target_col = df.columns[-1]

        X_full = df.drop(columns=[target_col]).copy()
        y_full = df[target_col].copy()

        if self.verbose:
            print(f"   Samples: {len(X_full)}, Features: {X_full.shape[1]}")

        # ============================================================
        # [2] OPTIONAL: TUNE GAN ON REFERENCE SPLIT
        # ============================================================
        if tune_synthetic and self._synthesizer is None:
            if self.verbose:
                print(f"\n[2/6] Tuning GAN hyperparameters...")

            if self.task_type == 'classification':
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE, stratify=y_full
                )
            else:
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )

            X_ref_train_proc, _, y_ref_train_proc, _, _ = self.data_loader.prepare_data(
                X_ref_train, X_ref_test, y_ref_train, y_ref_test, task_type=self.task_type
            )

            if self.task_type == 'classification':
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE, stratify=y_ref_train_proc
                )
            else:
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )

            ref_generator = SyntheticDataGenerator(method=self.synth_method, task_type=self.task_type)
            ref_generator.fit(
                X_train=X_ref_train_proc,
                y_train=y_ref_train_proc,
                X_val=X_ref_val_proc,
                y_val=y_ref_val_proc,
                tune_hyperparams=True,
                n_trials=n_tune_trials,
                quality_metric='swd',
                verbose=self.verbose
            )

            self._best_hyperparams = ref_generator.best_hyperparams
            self._synthesizer = ref_generator.synthesizer
            self._synth_generator = ref_generator

            if self.verbose:
                print(f"   Best hyperparameters: {self._best_hyperparams}")
        else:
            if self.verbose:
                print(f"\n[2/6] Skipping GAN tuning")

        # ============================================================
        # [3] GET ALL MODEL ARCHITECTURES
        # ============================================================
        if self.verbose:
            print(f"\n[3/6] Setting up model architectures...")

        u_eval, u_cal = self._get_architecture_universes()
        n_total_models = len(u_eval) + len(u_cal)
        pool_regime = self._standard_pool_regime()
        _, _, initial_pool_meta = self._build_model_pools(pool_regime, M_calibration, fold_idx=0)
        M_calibration = initial_pool_meta["M_calibration"]

        if self.verbose:
            print(f"   Total: {n_total_models}, H_cal: {M_calibration}, H_eval: {self.pool_config.n_eval}")

        # ============================================================
        # [4] SETUP K-FOLD CROSS-VALIDATION
        # ============================================================
        if self.verbose:
            print(f"\n[4/6] Setting up {n_folds}-fold cross-validation...")

        if self.task_type == 'classification':
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full, y_full)
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full)

        fold_results = []
        # Per-method accumulators for the Spearman correlations across folds.
        all_uncalibrated_spearmans = []
        all_calibrated_spearmans_by_method = {m: [] for m in calibration_methods}

        # Build (once) the registry of calibrator instances for all requested methods.
        calibrator_registry = self._init_calibration_registry(calibration_methods)

        # ============================================================
        # [5] RUN EXPERIMENT FOR EACH FOLD
        # ============================================================
        if self.verbose:
            print(f"\n[5/6] Running {n_folds}-fold experiment...")

        for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"FOLD {fold_idx + 1}/{n_folds}")
                print(f"{'='*70}")

            # Split data
            X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
            y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
            X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
            y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

            X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = self.data_loader.prepare_data(
                X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=self.task_type
            )

            if self.verbose:
                print(f"   D_train size: {len(X_train_fold_proc)}")
                print(f"   D_test size: {len(X_test_proc)}")

            # Split for calibration
            if self.task_type == 'classification':
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx,
                    stratify=y_train_fold_proc
                )
            else:
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx
                )

            # Build role-disjoint architecture pools for this fold.
            architectures_M_test, architectures_M_train, pool_meta = self._build_model_pools(
                pool_regime, M_calibration, fold_idx
            )

            m_train_names = [a.name for a in architectures_M_train]
            m_test_names = [a.name for a in architectures_M_test]

            if self.verbose:
                print(f"   M_train models: {m_train_names[:3]}... ({len(m_train_names)} total)")
                print(f"   M_test models: {m_test_names[:3]}... ({len(m_test_names)} total)")

            # Train generative model
            if self.verbose:
                print(f"   Training {self.synth_method}...")

            fold_generator = self._train_generative_model_for_fold(
                X_train_fold_proc, y_train_fold_proc,
                use_cached_hyperparams=(self._best_hyperparams is not None)
            )

            # Generate synthetic data (ONE draw, shared by every calibration method)
            n_synth = int(len(X_test_proc) * synth_size_multiplier)
            X_synth, y_synth = fold_generator.generate(n_samples=n_synth)

            if self.task_type == 'classification':
                y_synth = y_synth.astype(int)
            else:
                y_synth = y_synth.astype(float)

            # Train M_train models (shared by every calibration method)
            trained_m_train_models = []
            for config in architectures_M_train:
                model = self._train_pool_model(config, X_train_calib, y_train_calib, "calibration", fold_idx)
                trained_m_train_models.append(model)

            # --------------------------------------------------------
            # Fit EVERY requested calibration method on the SAME
            # trained_m_train_models / X_synth / y_synth / X_test_calib / y_test_calib
            # --------------------------------------------------------
            for method in calibration_methods:
                self._fit_calibrator_for_method(
                    method=method,
                    calibrator=calibrator_registry[method],
                    calibration_models=trained_m_train_models,
                    X_synth=X_synth,
                    y_synth=y_synth,
                    X_real_val=X_test_calib,
                    y_real_val=y_test_calib,
                )

            # Train M_test models
            trained_m_test_models = []
            for config in architectures_M_test:
                model = self._train_pool_model(config, X_train_fold_proc, y_train_fold_proc, "evaluation", fold_idx)
                trained_m_test_models.append(model)

            # Compute uncalibrated losses ONCE per model (method-independent)
            fold_real_losses = []
            fold_synth_losses = []
            fold_model_names = []
            fold_per_sample_real = []
            fold_per_sample_synth = []

            # Per-method containers
            fold_calib_losses_by_method = {m: [] for m in calibration_methods}
            fold_per_sample_calib_by_method = {m: [] for m in calibration_methods}

            for config, model in zip(architectures_M_test, trained_m_test_models):
                real_eval = self.model_selector.evaluate_model(model, X_test_proc, y_test_proc)
                synth_eval = self.model_selector.evaluate_model(model, X_synth, y_synth)

                fold_real_losses.append(real_eval['loss'])
                fold_synth_losses.append(synth_eval['loss'])
                fold_model_names.append(config.name)

                per_sample_real = calibrator_registry[primary_method]._compute_sample_losses(model, X_test_proc, y_test_proc) \
                    if hasattr(calibrator_registry[primary_method], "_compute_sample_losses") \
                    else calibrator_registry[primary_method].compute_sample_losses(model, X_test_proc, y_test_proc)
                per_sample_synth = calibrator_registry[primary_method]._compute_sample_losses(model, X_synth, y_synth) \
                    if hasattr(calibrator_registry[primary_method], "_compute_sample_losses") \
                    else calibrator_registry[primary_method].compute_sample_losses(model, X_synth, y_synth)

                fold_per_sample_real.append(per_sample_real)
                fold_per_sample_synth.append(per_sample_synth)

                for method in calibration_methods:
                    calib = calibrator_registry[method]
                    calib_loss = calib.evaluate_calibrated_loss(model, X_synth, y_synth)
                    fold_calib_losses_by_method[method].append(calib_loss)

                    method_weights = calib.compute_weights_for_samples(y_synth)
                    fold_per_sample_calib_by_method[method].append(per_sample_synth * method_weights * n_synth)

            fold_real_losses = np.array(fold_real_losses)
            fold_synth_losses = np.array(fold_synth_losses)

            # Compute correlations (uncalibrated, once) and per-method (calibrated)
            uncalib_spearman, uncalib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_synth_losses
            )
            all_uncalibrated_spearmans.append(uncalib_spearman)

            rank_analysis_uncalib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_synth_losses
            )

            calibration_methods_fold_result = {}
            for method in calibration_methods:
                fold_calib_losses = np.array(fold_calib_losses_by_method[method])
                calib_spearman, calib_pvalue = self.ci_estimator.compute_spearman(
                    fold_real_losses, fold_calib_losses
                )
                all_calibrated_spearmans_by_method[method].append(calib_spearman)

                rank_analysis_calib = self.metrics.compute_rank_preservation_with_guarantees(
                    fold_real_losses, fold_calib_losses
                )

                calibration_methods_fold_result[method] = {
                    'calibrated_synth_losses': fold_calib_losses,
                    'calibrated_spearman': calib_spearman,
                    'calibrated_pvalue': calib_pvalue,
                    'rank_analysis_calibrated': rank_analysis_calib,
                    'per_sample_calibrated_losses': fold_per_sample_calib_by_method[method],
                    'weights': calibrator_registry[method].compute_weights_for_samples(y_synth),
                }

                if self.verbose:
                    print(f"   [{method}] Calibrated \u03c1: {calib_spearman:.3f} "
                            f"({calib_spearman - uncalib_spearman:+.3f})")

            # Store fold results (backward-compatible top-level fields mirror `primary_method`)
            primary = calibration_methods_fold_result[primary_method]
            fold_result = {
                'fold': fold_idx + 1,
                'n_train_calib': len(X_train_calib),
                'n_test_calib': len(X_test_calib),
                'n_test': len(X_test_proc),
                'n_synth': n_synth,
                'm_train_architectures': m_train_names,
                'm_test_architectures': m_test_names,
                'real_losses': fold_real_losses,
                'synth_losses': fold_synth_losses,
                'model_names': fold_model_names,
                'per_sample_real_losses': fold_per_sample_real,
                'per_sample_synth_losses': fold_per_sample_synth,
                'uncalibrated_spearman': uncalib_spearman,
                'uncalibrated_pvalue': uncalib_pvalue,
                'rank_analysis_uncalibrated': rank_analysis_uncalib,
                # Per-method breakdown: weights/losses/correlations for ALL methods fit this run.
                'calibration_methods': calibration_methods_fold_result,
                # Backward-compatible aliases (mirror the primary/default method).
                'calibrated_synth_losses': primary['calibrated_synth_losses'],
                'calibrated_spearman': primary['calibrated_spearman'],
                'calibrated_pvalue': primary['calibrated_pvalue'],
                'rank_analysis_calibrated': primary['rank_analysis_calibrated'],
                'per_sample_calibrated_losses': primary['per_sample_calibrated_losses'],
                'weights': primary['weights'],
            }
            if plot_weight_projection:
                fold_result["weight_projection_payload"] = {
                    "X_train_calib": X_train_calib,
                    "X_test_calib": X_test_calib,
                    "X_synth": X_synth,
                    "y_train_calib": y_train_calib,
                    "y_test_calib": y_test_calib,
                    "y_synth": y_synth,
                }
                if projection_include_outer_test:
                    fold_result["weight_projection_payload"]["X_test_proc"] = X_test_proc
                    fold_result["weight_projection_payload"]["y_test_proc"] = y_test_proc
                for method in calibration_methods:
                    calibrator = calibrator_registry[method]
                    fold_result["calibration_methods"][method]["loss_matrix"] = getattr(calibrator, "loss_matrix", None)
                    fold_result["calibration_methods"][method]["real_losses"] = getattr(calibrator, "real_losses", None)
            self._attach_pool_metadata(
                fold_result, pool_meta, architectures_M_test, architectures_M_train,
                fold_real_losses, fold_synth_losses, primary['calibrated_synth_losses'],
            )
            fold_results.append(fold_result)

            if self.verbose:
                print(f"\n   Uncalibrated \u03c1: {uncalib_spearman:.3f}")

        # ============================================================
        # [6] AGGREGATE RESULTS
        # ============================================================
        if self.verbose:
            print(f"\n[6/6] Computing aggregate statistics...")

        uncalib_stats = self.ci_estimator.aggregate_ci_from_samples(all_uncalibrated_spearmans)

        calib_stats_by_method = {}
        for method in calibration_methods:
            calib_stats_by_method[method] = self.ci_estimator.aggregate_ci_from_samples(
                all_calibrated_spearmans_by_method[method]
            )

        if self.verbose:
            print(f"\n{'='*80}")
            print(f"AGGREGATE RESULTS ({n_folds} folds)")
            print(f"{'='*80}")
            print(f"Uncalibrated: {uncalib_stats['mean']:.3f} \u00b1 {uncalib_stats['std']:.3f}")
            print(f"  95% CI: [{uncalib_stats['ci_lower']:.3f}, {uncalib_stats['ci_upper']:.3f}]")
            for method in calibration_methods:
                s = calib_stats_by_method[method]
                print(f"[{method}] Calibrated:   {s['mean']:.3f} \u00b1 {s['std']:.3f}")
                print(f"  95% CI: [{s['ci_lower']:.3f}, {s['ci_upper']:.3f}]")

        # Cache data (last fold, same convention as before the fix)
        self.X_real = X_test_proc
        self.y_real = y_test_proc
        self.X_synth = X_synth
        self.y_synth = y_synth
        self._synth_data_cached = (X_synth, y_synth)

        if self._synthesizer is None and fold_generator is not None:
            if hasattr(fold_generator, 'synthesizer') and fold_generator.synthesizer is not None:
                self._synthesizer = fold_generator.synthesizer
            elif hasattr(fold_generator, '_tabpfgen') and fold_generator._tabpfgen is not None:
                self._synthesizer = fold_generator
            elif hasattr(fold_generator, '_tabddpm_plugin') and fold_generator._tabddpm_plugin is not None:
                self._synthesizer = fold_generator
            else:
                self._synthesizer = fold_generator
            self._synth_generator = fold_generator

        def _fit_cross_fitted_eta(X, y, X_eval, task_type="classification",
                                    n_splits=5, base_estimator=None, random_state=None):
            X_arr = X.values if hasattr(X, "values") else np.asarray(X)
            y_arr = y.values if hasattr(y, "values") else np.asarray(y)
            X_eval_arr = X_eval.values if hasattr(X_eval, "values") else np.asarray(X_eval)

            if base_estimator is None:
                if task_type == "classification":
                    base_estimator = XGBClassifier(
                        n_estimators=300, max_depth=5, learning_rate=0.1,
                        tree_method="hist", n_jobs=-1, verbosity=0
                    )
                else:  # regression
                    base_estimator = XGBRegressor(
                        n_estimators=300, max_depth=5, learning_rate=0.1,
                        tree_method="hist", n_jobs=-1, verbosity=0
                    )

            # Use StratifiedKFold for classification, KFold for regression
            if task_type == "classification":
                splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            else:  # regression
                splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            
            fold_preds = []

            for train_idx, _ in splitter.split(X_arr, y_arr):
                model = clone(base_estimator)
                model.fit(X_arr[train_idx], y_arr[train_idx])
                # For classification, use predict_proba; for regression, use predict
                if task_type == "classification":
                    pred = model.predict_proba(X_eval_arr)[:, 1]
                else:  # regression
                    pred = model.predict(X_eval_arr)
                fold_preds.append(pred)

            return np.mean(np.stack(fold_preds, axis=0), axis=0)

        # SHAP analysis + weight decomposition, run PER METHOD on the last fold's cached data
        shap_analyzer_by_method = {}
        weight_decomposition_by_method = {}

        # Oracle predictions are method-independent, so compute them only once.
        oracle_real_preds = None
        oracle_synth_preds = None
        if self._synth_data_cached is not None:
            oracle_real_probs = _fit_cross_fitted_eta(
                X=X_train_calib, y=y_train_calib, X_eval=X_synth,
                task_type=self.task_type, random_state=CV_RANDOM_STATE + fold_idx,
            )
            oracle_real_preds = (oracle_real_probs >= 0.5).astype(int) if self.task_type == 'classification' else oracle_real_probs

            oracle_synth_probs = _fit_cross_fitted_eta(
                X=X_synth, y=y_synth, X_eval=X_synth,
                task_type=self.task_type, random_state=CV_RANDOM_STATE + fold_idx,
            )
            oracle_synth_preds = (oracle_synth_probs >= 0.5).astype(int) if self.task_type == 'classification' else oracle_synth_probs

        for method in calibration_methods:
            calib = calibrator_registry[method]
            calibration_weights = calib.compute_weights_for_samples(y_synth)

            if analyze_shap and self._synth_data_cached is not None and calibration_weights is not None and len(calibration_weights) > 0:
                y_real_values = y_test_proc.values if hasattr(y_test_proc, 'values') else np.array(y_test_proc)
                shap_analyzer_by_method[method] = self.analyze_calibration_weights_with_shap(
                    X_synth=X_synth,
                    y_synth=y_synth,
                    calibration_weights=calibration_weights,
                    X_real=X_test_proc,
                    y_real=y_real_values,
                    plot_types=shap_plot_types,
                    max_display=shap_max_display,
                    verbose=self.verbose
                )

            if calibration_weights is not None and len(calibration_weights) > 0 and oracle_real_preds is not None:
                weight_decomposition_by_method[method] = self.analyze_weight_decomposition(
                    weights=calibration_weights,
                    X_synth=X_synth,
                    y_synth=y_synth,
                    X_real=X_test_calib,
                    y_real=y_test_calib,
                    eval_models=trained_m_test_models,
                    oracle_real_preds=oracle_real_preds,
                    oracle_synth_preds=oracle_synth_preds,
                    verbose=self.verbose,
                )

        self.results = {
            'dataset': self.dataset_name,
            'synth_method': self.synth_method,
            'task_type': self.task_type,
            'n_folds': n_folds,
            'M_calibration': M_calibration,
            'n_evaluation_models': self.pool_config.n_eval,
            'calibration_methods_used': calibration_methods,
            'fold_results': fold_results,
            'iteration_results': fold_results,
            'uncalibrated_stats': uncalib_stats,
            'uncalibrated_spearmans': all_uncalibrated_spearmans,
            # Per-method aggregate stats/correlations, plus SHAP/weight-decomposition per method.
            'calibration_methods_stats': calib_stats_by_method,
            'calibration_methods_spearmans': all_calibrated_spearmans_by_method,
            'shap_analyzer_by_method': shap_analyzer_by_method,
            'weight_decomposition_by_method': weight_decomposition_by_method,
            # Backward-compatible top-level aliases (mirror the primary/default method).
            'calibrated_stats': calib_stats_by_method[primary_method],
            'calibrated_spearmans': all_calibrated_spearmans_by_method[primary_method],
            'shap_analyzer': shap_analyzer_by_method.get(primary_method),
            'weight_decomposition': weight_decomposition_by_method.get(primary_method),
        }

        if plot_weight_projection:
            self.results["weight_projection_summaries"] = self._run_weight_projection_from_results(
                fold_results=fold_results,
                projection_method=projection_method,
                projection_folds=projection_folds,
                include_outer_test=projection_include_outer_test,
                seed=projection_seed,
                sample_threshold=projection_sample_threshold,
                colour_by_class=projection_colour_by_class,
                colour_by_y=projection_colour_by_y,
                weight_scale=projection_weight_scale,
            )

        if self.verbose:
            print(f"\n{'='*80}")
            print("EXPERIMENT COMPLETE!")
            print(f"{'='*80}")

        return self.results

    def _select_diverse_calibration_models(
        self,
        trained_models: List[Any],
        architectures: List[Any],
        X_val: pd.DataFrame,
        y_val: pd.Series,
        M_calibration: int
    ) -> Tuple[List[Any], List[Any], List[Any], List[Any]]:
        """
        Select M_calibration models with maximally equal gaps in loss value space.
        Guarantees: all selected models have distinct losses (no duplicates by value).
        """
        all_losses = np.array([
            self.model_selector.evaluate_model(m, X_val, y_val)['loss']
            for m in trained_models
        ])

        n_total = len(trained_models)
        M = min(M_calibration, n_total)

            # Use one representative for each distinct loss value.
        sorted_indices = np.argsort(all_losses)
        sorted_losses  = all_losses[sorted_indices]

            # Keep the first model for each unique loss.
        unique_mask = np.concatenate([[True], np.diff(sorted_losses) > 1e-9])
        unique_sorted_indices = sorted_indices[unique_mask]
        unique_sorted_losses  = sorted_losses[unique_mask]
        n_unique = len(unique_sorted_losses)

        if self.verbose:
            print(f"  Unique loss values: {n_unique}/{n_total}")

        M = min(M, n_unique)

        if M == 1:
            mid = n_unique // 2
            best_selected = [unique_sorted_indices[mid]]

        elif M >= n_unique:
            best_selected = list(unique_sorted_indices)

        else:
            min_possible_gap = np.diff(unique_sorted_losses).min()
            max_possible_gap = (unique_sorted_losses[-1] - unique_sorted_losses[0]) / (M - 1)

            if self.verbose and max_possible_gap < 10 * min_possible_gap:
                print(f"  WARNING: loss pool is highly clustered "
                    f"(range={unique_sorted_losses[-1]-unique_sorted_losses[0]:.4f}, "
                    f"min_gap={min_possible_gap:.4f}). "
                    f"Equal spacing may be limited by pool diversity.")

            best_std = np.inf
            best_selected = None

            for step in np.linspace(min_possible_gap, max_possible_gap, num=200):
                for start_pos in range(n_unique):
                    targets = unique_sorted_losses[start_pos] + step * np.arange(M)

                    if targets[-1] > unique_sorted_losses[-1] + 1e-9:
                        break

                    chosen_pos = []
                    used = set()
                    valid = True

                    for t in targets:
                        dists = np.abs(unique_sorted_losses - t)
                        for u in used:
                            dists[u] = np.inf
                        best_pos = int(np.argmin(dists))

                        if np.isinf(dists[best_pos]):
                            valid = False
                            break

                        # Reject targets that are too far from any loss value.
                        if abs(unique_sorted_losses[best_pos] - t) > step * 0.5 + 1e-9:
                            valid = False
                            break

                        chosen_pos.append(best_pos)
                        used.add(best_pos)

                    if not valid or len(chosen_pos) < M:
                        continue

                    gaps = np.diff(unique_sorted_losses[chosen_pos])
                    std = gaps.std()
                    if std < best_std:
                        best_std = std
                        best_selected = [unique_sorted_indices[p] for p in chosen_pos]

            # Fallback: rank-based selection
            if best_selected is None:
                positions = np.round(
                    np.linspace(0, n_unique - 1, M)
                ).astype(int)
                positions = list(dict.fromkeys(positions))
                best_selected = [unique_sorted_indices[p] for p in positions]

                if self.verbose:
                    print("  FALLBACK: rank-based selection (pool too clustered for value-based equal spacing)")

        selected  = best_selected
        remaining = [i for i in range(n_total) if i not in selected]

        if self.verbose:
            sel_losses = np.sort(all_losses[selected])
            gaps = np.diff(sel_losses)
            print(f"  Selected losses : {sel_losses.round(4).tolist()}")
            print(f"  Gaps            : {gaps.round(4).tolist()}")
            print(f"  std(gaps)       : {gaps.std():.5f}  mean(gaps): {gaps.mean():.4f}")

        archs_train  = [architectures[i] for i in selected]
        archs_test   = [architectures[i] for i in remaining]
        models_train = [trained_models[i] for i in selected]
        models_test  = [trained_models[i] for i in remaining]

        return archs_train, archs_test, models_train, models_test

    def run_kfold_kmm_calibration_experiment(self,
                                                n_folds: int = 5,
                                                M_calibration: Optional[int] = None,
                                                synth_size_multiplier: float = 1.0,
                                                calib_test_ratio: float = 0.2,
                                                tune_synthetic: bool = False,
                                                n_tune_trials: int = 40,
                                                analyze_shap: bool = True,
                                                shap_plot_types: List[str] = ["dot"],
                                                shap_max_display: int = 15) -> Dict:
        """
        K-fold cross-validation experiment using Kernel Mean Matching (KMM)
        calibration (ported from awesomeslayer/Importance-reweighting).
        Structurally identical to run_kfold_density_calibration_experiment;
        only the calibrator and its fit/weight calls differ.
        """
        if self.verbose:
            print("\n" + "=" * 80)
            print("K-FOLD KMM CALIBRATION EXPERIMENT")
            print("=" * 80)
            print(f"\n[1/6] Loading dataset: {self.dataset_name}...")

        df = self.data_loader.load_uci_dataset(self.dataset_name)
        target_col = None
        for col in ['income', 'target', 'class']:
            if col in df.columns:
                target_col = col
                break
        if target_col is None:
            target_col = df.columns[-1]

        X_full = df.drop(columns=[target_col]).copy()
        y_full = df[target_col].copy()

        if self.verbose:
            print(f"   Samples: {len(X_full)}, Features: {X_full.shape[1]}")

        if tune_synthetic and self._synthesizer is None:
            # identical GAN-tuning block as run_kfold_density_calibration_experiment
            if self.task_type == 'classification':
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE, stratify=y_full
                )
            else:
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )
            X_ref_train_proc, _, y_ref_train_proc, _, _ = self.data_loader.prepare_data(
                X_ref_train, X_ref_test, y_ref_train, y_ref_test, task_type=self.task_type
            )
            if self.task_type == 'classification':
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE, stratify=y_ref_train_proc
                )
            else:
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )
            ref_generator = SyntheticDataGenerator(method=self.synth_method, task_type=self.task_type)
            ref_generator.fit(
                X_train=X_ref_train_proc, y_train=y_ref_train_proc,
                X_val=X_ref_val_proc, y_val=y_ref_val_proc,
                tune_hyperparams=True, n_trials=n_tune_trials,
                quality_metric='swd', verbose=self.verbose
            )
            self._best_hyperparams = ref_generator.best_hyperparams
            self._synthesizer = ref_generator.synthesizer
            self._synth_generator = ref_generator
            if self.verbose:
                print(f"   Best hyperparameters: {self._best_hyperparams}")
        else:
            if self.verbose:
                print(f"\n[2/6] Skipping GAN tuning")

        if self.verbose:
            print(f"\n[3/6] Setting up model architectures...")
            print(f"   KMM config: kern={self.kmm_kern}, B={self.kmm_B}, eps={self.kmm_eps}, sigma={self.kmm_sigma}")

        u_eval, u_cal = self._get_architecture_universes()
        n_total_models = len(u_eval) + len(u_cal)
        pool_regime = self._standard_pool_regime()
        _, _, initial_pool_meta = self._build_model_pools(pool_regime, M_calibration, fold_idx=0)
        M_calibration = initial_pool_meta["M_calibration"]
        if self.verbose:
            print(f"   Total: {n_total_models}, H_cal: {M_calibration}, H_eval: {self.pool_config.n_eval}")

        if self.verbose:
            print(f"\n[4/6] Setting up {n_folds}-fold cross-validation...")
        if self.task_type == 'classification':
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full, y_full)
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full)

        fold_results = []
        all_uncalibrated_spearmans = []
        all_calibrated_spearmans = []
        kmm_calibrator = None

        if self.verbose:
            print(f"\n[5/6] Running {n_folds}-fold experiment...")

        for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
            if self.verbose:
                print(f"\n{'='*70}\nFOLD {fold_idx + 1}/{n_folds}\n{'='*70}")

            kmm_calibrator = SyntheticKMMCalibration(
                kern=self.kmm_kern,
                B=self.kmm_B,
                eps=self.kmm_eps,
                sigma=self.kmm_sigma,
                max_real_ref=self.kmm_max_real_ref,
                max_synth_ref=self.kmm_max_synth_ref,
                random_state=CV_RANDOM_STATE + fold_idx,
                verbose=self.verbose,
                task_type=self.task_type,
                loss_type=self.loss_type,
            )

            X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
            y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
            X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
            y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

            X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = self.data_loader.prepare_data(
                X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=self.task_type
            )

            if self.task_type == 'classification':
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc, test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx, stratify=y_train_fold_proc
                )
            else:
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc, test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx
                )

            architectures_M_test, architectures_M_train, pool_meta = self._build_model_pools(
                pool_regime, M_calibration, fold_idx
            )

            fold_generator = self._train_generative_model_for_fold(
                X_train_fold_proc, y_train_fold_proc,
                use_cached_hyperparams=(self._best_hyperparams is not None)
            )

            n_synth = int(len(X_test_proc) * synth_size_multiplier)
            X_synth, y_synth = fold_generator.generate(n_samples=n_synth)

            if self.task_type == 'classification':
                y_synth = y_synth.astype(int)
            else:
                y_synth = y_synth.astype(float)

            pool_meta["h_cal_trained"] = False

            # Fit KMM directly against the D_synth actually used for evaluation,
            # so weight/loss vectors stay aligned (unlike density calibration,
            # KMM needs no separate y_synth for weight computation).
            kmm_calibrator.fit(X_real=X_test_calib, X_synth=X_synth)
            fold_weights = kmm_calibrator.compute_weights_for_samples()

            trained_m_test_models = [
                self._train_pool_model(config, X_train_fold_proc, y_train_fold_proc, "evaluation", fold_idx)
                for config in architectures_M_test
            ]

            fold_real_losses, fold_synth_losses, fold_calib_losses, fold_model_names = [], [], [], []
            fold_per_sample_real, fold_per_sample_synth, fold_per_sample_calib = [], [], []

            for config, model in zip(architectures_M_test, trained_m_test_models):
                real_eval = self.model_selector.evaluate_model(model, X_test_proc, y_test_proc)
                synth_eval = self.model_selector.evaluate_model(model, X_synth, y_synth)
                calib_loss = kmm_calibrator.evaluate_calibrated_loss(model, X_synth, y_synth)

                fold_real_losses.append(real_eval['loss'])
                fold_synth_losses.append(synth_eval['loss'])
                fold_calib_losses.append(calib_loss)
                fold_model_names.append(config.name)

                per_sample_real = kmm_calibrator._compute_sample_losses(model, X_test_proc, y_test_proc)
                per_sample_synth = kmm_calibrator._compute_sample_losses(model, X_synth, y_synth)
                per_sample_calib = per_sample_synth * fold_weights  # weights sum to 1

                fold_per_sample_real.append(per_sample_real)
                fold_per_sample_synth.append(per_sample_synth)
                fold_per_sample_calib.append(per_sample_calib)

            fold_real_losses = np.array(fold_real_losses)
            fold_synth_losses = np.array(fold_synth_losses)
            fold_calib_losses = np.array(fold_calib_losses)

            uncalib_spearman, uncalib_pvalue = self.ci_estimator.compute_spearman(fold_real_losses, fold_synth_losses)
            calib_spearman, calib_pvalue = self.ci_estimator.compute_spearman(fold_real_losses, fold_calib_losses)

            rank_analysis_uncalib = self.metrics.rank_preservation(fold_synth_losses, fold_real_losses)
            rank_analysis_calib = self.metrics.rank_preservation(fold_calib_losses, fold_real_losses)

            all_uncalibrated_spearmans.append(uncalib_spearman)
            all_calibrated_spearmans.append(calib_spearman)

            if self.verbose:
                print(f"\n   Uncalibrated rho: {uncalib_spearman:.3f}")
                print(f"   KMM-calibrated rho: {calib_spearman:.3f}")

            fold_result = {
                'fold': fold_idx,
                'model_names': fold_model_names,
                'real_losses': fold_real_losses,
                'synth_losses': fold_synth_losses,
                'calibrated_synth_losses': fold_calib_losses,
                'uncalibrated_spearman': uncalib_spearman,
                'uncalibrated_pvalue': uncalib_pvalue,
                'calibrated_spearman': calib_spearman,
                'calibrated_pvalue': calib_pvalue,
                'rank_analysis_uncalibrated': rank_analysis_uncalib,
                'rank_analysis_calibrated': rank_analysis_calib,
                'per_sample_real_losses': fold_per_sample_real,
                'per_sample_synth_losses': fold_per_sample_synth,
                'per_sample_calibrated_losses': fold_per_sample_calib,
                'weights': fold_weights,
            }
            self._attach_pool_metadata(
                fold_result, pool_meta, architectures_M_test, architectures_M_train,
                fold_real_losses, fold_synth_losses, fold_calib_losses,
            )
            fold_results.append(fold_result)

        uncalib_stats = self.ci_estimator.aggregate_ci_from_samples(all_uncalibrated_spearmans)
        calib_stats = self.ci_estimator.aggregate_ci_from_samples(all_calibrated_spearmans)

        if self.verbose:
            print(f"\n[6/6] Aggregating results across {n_folds} folds...")
            print(f"Uncalibrated: {uncalib_stats['mean']:.3f} +/- {uncalib_stats['std']:.3f}")
            print(f"KMM-calibrated: {calib_stats['mean']:.3f} +/- {calib_stats['std']:.3f}")

        weight_decomposition = None
        calibration_weights = kmm_calibrator.compute_weights_for_samples() if kmm_calibrator is not None else None

        if analyze_shap and calibration_weights is not None and len(calibration_weights) > 0:
            try:
                self.analyze_calibration_weights_with_shap(
                    X_synth=X_synth, calibration_weights=calibration_weights,
                    plot_types=shap_plot_types, max_display=shap_max_display,
                )
            except Exception as exc:
                if self.verbose:
                    print(f"   SHAP analysis skipped: {exc!r}")
            try:
                weight_decomposition = self.analyze_weight_decomposition(
                    weights=calibration_weights, X_synth=X_synth,
                )
            except Exception as exc:
                if self.verbose:
                    print(f"   Weight decomposition skipped: {exc!r}")

        self._last_kmm_calibrator = kmm_calibrator

        return {
            'dataset': self.dataset_name,
            'synth_method': self.synth_method,
            'task_type': self.task_type,
            'M_calibration': M_calibration,
            'n_evaluation_models': self.pool_config.n_eval,
            'n_folds': n_folds,
            'fold_results': fold_results,
            'uncalibrated_stats': uncalib_stats,
            'calibrated_stats': calib_stats,
            'uncalibrated_spearmans': all_uncalibrated_spearmans,
            'calibrated_spearmans': all_calibrated_spearmans,
            'calibration_weights': calibration_weights,
            'weight_decomposition': weight_decomposition,
            'kmm_hyperparams': {'kern': self.kmm_kern, 'B': self.kmm_B, 'eps': self.kmm_eps, 'sigma': self.kmm_sigma},
        }

    def run_kfold_bpr_calibration_experiment(self,
                                             n_folds: int = 5,
                                             M_calibration: Optional[int] = None,
                                             synth_size_multiplier: float = 1.0,
                                             calib_test_ratio: float = 0.2,
                                             tune_synthetic: bool = False,
                                             n_tune_trials: int = 40,
                                             analyze_shap: bool = True,
                                             shap_plot_types: List[str] = ["dot"],
                                             shap_max_display: int = 15) -> Dict:
        """
        Main experiment pipeline with K-fold cross-validation using BPR calibration.

        Pipeline for each fold:

        1. Split data: D_train (fold train), D_test (fold test)
        2. Further split D_train -> D_train_calib, D_test_calib
        3. Fit preprocessing on D_train_calib, apply to D_test_calib and D_test
        4. Train generative model on D_train_calib (fixed hyperparams)
        5. Split all architectures -> M_train (calibration), M_test (evaluation)
        6. Train M_train and M_test models on D_train_calib
        7. Generate D_synth_test (size = len(D_test))
        8. Compute losses for M_train on D_test_calib, train BPR calibrator
        9. For M_test: compute losses on D_test, D_synth (uncalibrated), D_synth (calibrated)
        10. Compute Spearman correlation for uncalibrated and calibrated rankings

        Args:
            n_folds: Number of cross-validation folds
            M_calibration: Number of models for calibration
            synth_size_multiplier: Multiplier for synthetic data size
            calib_test_ratio: Ratio of train data for calibration test
            tune_synthetic: Whether to tune GAN hyperparameters
            n_tune_trials: Number of Optuna trials for tuning
            analyze_shap: Whether to perform SHAP analysis
            shap_plot_types: SHAP plot types
            shap_max_display: Max features for SHAP plots

        Returns:
            Dictionary with comprehensive experiment results
        """
        bpr_calibrator = SyntheticBPRCalibrator(
            eps=self.bpr_eps,
            beta=self.bpr_beta,
            lambda_reg=self.bpr_lambda_reg,
            mu=self.bpr_mu,
            tau=self.bpr_tau,
            rho=self.bpr_rho,
            verbose=self.verbose,
            task_type=self.task_type,
            loss_type=self.loss_type
        )

        # ============================================================
        # [1] LOAD RAW DATA
        # ============================================================
        if self.verbose:
            print("\n" + "="*80)
            print("K-FOLD BPR CALIBRATION EXPERIMENT")
            print("="*80)
            print(f"\n[1/6] Loading dataset: {self.dataset_name}...")

        df = self.data_loader.load_uci_dataset(self.dataset_name)

        target_col = None
        for col in ['income', 'target', 'class']:
            if col in df.columns:
                target_col = col
                break
        if target_col is None:
            target_col = df.columns[-1]

        X_full = df.drop(columns=[target_col]).copy()
        y_full = df[target_col].copy()

        if self.verbose:
            print(f"   Samples: {len(X_full)}, Features: {X_full.shape[1]}")

        # ============================================================
        # [2] OPTIONAL: TUNE GAN ON REFERENCE SPLIT
        # ============================================================
        if tune_synthetic and self._synthesizer is None:
            if self.verbose:
                print(f"\n[2/6] Tuning GAN hyperparameters...")

            if self.task_type == 'classification':
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE, stratify=y_full
                )
            else:
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )

            X_ref_train_proc, _, y_ref_train_proc, _, _ = self.data_loader.prepare_data(
                X_ref_train, X_ref_test, y_ref_train, y_ref_test, task_type=self.task_type
            )

            if self.task_type == 'classification':
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE, stratify=y_ref_train_proc
                )
            else:
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )

            ref_generator = SyntheticDataGenerator(method=self.synth_method, task_type=self.task_type)
            ref_generator.fit(
                X_train=X_ref_train_proc,
                y_train=y_ref_train_proc,
                X_val=X_ref_val_proc,
                y_val=y_ref_val_proc,
                tune_hyperparams=True,
                n_trials=n_tune_trials,
                quality_metric='swd',
                verbose=self.verbose
            )

            self._best_hyperparams = ref_generator.best_hyperparams
            self._synthesizer = ref_generator.synthesizer
            self._synth_generator = ref_generator

            if self.verbose:
                print(f"   Best hyperparameters: {self._best_hyperparams}")
        else:
            if self.verbose:
                print(f"\n[2/6] Skipping GAN tuning")

        # ============================================================
        # [3] GET ALL MODEL ARCHITECTURES
        # ============================================================
        if self.verbose:
            print(f"\n[3/6] Setting up model architectures...")
            print(
                f"   BPR config: eps={self.bpr_eps}, beta={self.bpr_beta}, "
                f"lambda={self.bpr_lambda_reg}, mu={self.bpr_mu}, tau={self.bpr_tau}"
            )

        u_eval, u_cal = self._get_architecture_universes()
        n_total_models = len(u_eval) + len(u_cal)
        pool_regime = self._standard_pool_regime()
        _, _, initial_pool_meta = self._build_model_pools(pool_regime, M_calibration, fold_idx=0)
        M_calibration = initial_pool_meta["M_calibration"]

        if self.verbose:
            print(f"   Total: {n_total_models}, H_cal: {M_calibration}, H_eval: {self.pool_config.n_eval}")

        # ============================================================
        # [4] SETUP K-FOLD CROSS-VALIDATION
        # ============================================================
        if self.verbose:
            print(f"\n[4/6] Setting up {n_folds}-fold cross-validation...")

        if self.task_type == 'classification':
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full, y_full)
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full)

        fold_results = []
        all_uncalibrated_spearmans = []
        all_calibrated_spearmans = []

        # ============================================================
        # [5] RUN EXPERIMENT FOR EACH FOLD
        # ============================================================
        if self.verbose:
            print(f"\n[5/6] Running {n_folds}-fold experiment...")

        for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"FOLD {fold_idx + 1}/{n_folds}")
                print(f"{'='*70}")

            # Split data
            X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
            y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
            X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
            y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

            X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = self.data_loader.prepare_data(
                X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=self.task_type
            )

            if self.verbose:
                print(f"   D_train size: {len(X_train_fold_proc)}")
                print(f"   D_test size: {len(X_test_proc)}")

            # Split for calibration
            if self.task_type == 'classification':
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx,
                    stratify=y_train_fold_proc
                )
            else:
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx
                )

            # Build role-disjoint architecture pools for this fold.
            architectures_M_test, architectures_M_train, pool_meta = self._build_model_pools(
                pool_regime, M_calibration, fold_idx
            )

            m_train_names = [a.name for a in architectures_M_train]
            m_test_names = [a.name for a in architectures_M_test]
            
            if self.verbose:
                print(f"   M_train models: {m_train_names[:3]}... ({len(m_train_names)} total)")
                print(f"   M_test models: {m_test_names[:3]}... ({len(m_test_names)} total)")
            
            # Train generative model
            if self.verbose:
                print(f"   Training {self.synth_method}...")
            
            fold_generator = self._train_generative_model_for_fold(
                X_train_fold_proc, y_train_fold_proc,
                use_cached_hyperparams=(self._best_hyperparams is not None)
            )
            
            # Generate synthetic data
            n_synth = int(len(X_test_proc) * synth_size_multiplier)
            X_synth, y_synth = fold_generator.generate(n_samples=n_synth)
            
            if self.task_type == 'classification':
                y_synth = y_synth.astype(int)
            else:
                y_synth = y_synth.astype(float)
            
            # Train M_train models
            trained_m_train_models = []
            for config in architectures_M_train:
                model = self._train_pool_model(config, X_train_calib, y_train_calib, "calibration", fold_idx)
                trained_m_train_models.append(model)            

            # Fit BPR calibrator
            bpr_calibrator.fit(
                calibration_models=trained_m_train_models,
                X_synth=X_synth,
                y_synth=y_synth,
                X_real_val=X_test_calib,
                y_real_val=y_test_calib
            )

            fold_weights = bpr_calibrator.compute_weights_for_samples(y_synth)

            # Train M_test models
            trained_m_test_models = []
            for config in architectures_M_test:
                model = self._train_pool_model(config, X_train_fold_proc, y_train_fold_proc, "evaluation", fold_idx)
                trained_m_test_models.append(model)

            # Compute losses
            fold_real_losses = []
            fold_synth_losses = []
            fold_calib_losses = []
            fold_model_names = []

            fold_per_sample_real = []
            fold_per_sample_synth = []
            fold_per_sample_calib = []

            for config, model in zip(architectures_M_test, trained_m_test_models):
                real_eval = self.model_selector.evaluate_model(model, X_test_proc, y_test_proc)
                synth_eval = self.model_selector.evaluate_model(model, X_synth, y_synth)
                calib_loss = bpr_calibrator.evaluate_calibrated_loss(model, X_synth, y_synth)

                fold_real_losses.append(real_eval['loss'])
                fold_synth_losses.append(synth_eval['loss'])
                fold_calib_losses.append(calib_loss)
                fold_model_names.append(config.name)

                per_sample_real = bpr_calibrator._compute_sample_losses(model, X_test_proc, y_test_proc)
                per_sample_synth = bpr_calibrator._compute_sample_losses(model, X_synth, y_synth)
                per_sample_calib = per_sample_synth * fold_weights * n_synth

                fold_per_sample_real.append(per_sample_real)
                fold_per_sample_synth.append(per_sample_synth)
                fold_per_sample_calib.append(per_sample_calib)

            fold_real_losses = np.array(fold_real_losses)
            fold_synth_losses = np.array(fold_synth_losses)
            fold_calib_losses = np.array(fold_calib_losses)

            # Compute correlations
            uncalib_spearman, uncalib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_synth_losses
            )
            calib_spearman, calib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_calib_losses
            )

            all_uncalibrated_spearmans.append(uncalib_spearman)
            all_calibrated_spearmans.append(calib_spearman)

            # Rank preservation analysis
            rank_analysis_uncalib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_synth_losses
            )
            rank_analysis_calib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_calib_losses
            )

            # Store fold results
            fold_result = {
                'fold': fold_idx + 1,
                'n_train_calib': len(X_train_calib),
                'n_test_calib': len(X_test_calib),
                'n_test': len(X_test_proc),
                'n_synth': n_synth,
                'm_train_architectures': m_train_names,
                'm_test_architectures': m_test_names,
                'real_losses': fold_real_losses,
                'synth_losses': fold_synth_losses,
                'calibrated_synth_losses': fold_calib_losses,
                'uncalibrated_spearman': uncalib_spearman,
                'uncalibrated_pvalue': uncalib_pvalue,
                'calibrated_spearman': calib_spearman,
                'calibrated_pvalue': calib_pvalue,
                'rank_analysis_uncalibrated': rank_analysis_uncalib,
                'rank_analysis_calibrated': rank_analysis_calib,
                'model_names': fold_model_names,
                'per_sample_real_losses': fold_per_sample_real,
                'per_sample_synth_losses': fold_per_sample_synth,
                'per_sample_calibrated_losses': fold_per_sample_calib,
                'weights': bpr_calibrator.compute_weights_for_samples(y_synth)
            }
            self._attach_pool_metadata(
                fold_result, pool_meta, architectures_M_test, architectures_M_train,
                fold_real_losses, fold_synth_losses, fold_calib_losses,
            )
            fold_results.append(fold_result)

            if self.verbose:
                print(f"\n   Uncalibrated ρ: {uncalib_spearman:.3f}")
                print(f"   Calibrated ρ:   {calib_spearman:.3f} ({calib_spearman - uncalib_spearman:+.3f})")

        # ============================================================
        # [6] AGGREGATE RESULTS
        # ============================================================
        if self.verbose:
            print(f"\n[6/6] Computing aggregate statistics...")

        uncalib_stats = self.ci_estimator.aggregate_ci_from_samples(all_uncalibrated_spearmans)
        calib_stats = self.ci_estimator.aggregate_ci_from_samples(all_calibrated_spearmans)

        if self.verbose:
            print(f"\n{'='*80}")
            print(f"AGGREGATE RESULTS ({n_folds} folds)")
            print(f"{'='*80}")
            print(f"Uncalibrated: {uncalib_stats['mean']:.3f} ± {uncalib_stats['std']:.3f}")
            print(f"  95% CI: [{uncalib_stats['ci_lower']:.3f}, {uncalib_stats['ci_upper']:.3f}]")
            print(f"Calibrated:   {calib_stats['mean']:.3f} ± {calib_stats['std']:.3f}")
            print(f"  95% CI: [{calib_stats['ci_lower']:.3f}, {calib_stats['ci_upper']:.3f}]")

        # Cache data
        self.xreal = X_test_proc
        self.yreal = y_test_proc
        self.xsynth = X_synth
        self.ysynth = y_synth
        self._synth_data_cached = (X_synth, y_synth)

        if self._synthesizer is None and fold_generator is not None:
            # Store the underlying synthesizer for SDK methods (CTGAN, TVAE, GaussianCopula)
            if hasattr(fold_generator, 'synthesizer') and fold_generator.synthesizer is not None:
                self._synthesizer = fold_generator.synthesizer
            # For TabPFGen, store the generator itself
            elif hasattr(fold_generator, '_tabpfgen') and fold_generator._tabpfgen is not None:
                self._synthesizer = fold_generator
            # For TabDDPM, store the plugin
            elif hasattr(fold_generator, '_tabddpm_plugin') and fold_generator._tabddpm_plugin is not None:
                self._synthesizer = fold_generator
            else:
                # Fallback: store the whole generator
                self._synthesizer = fold_generator
            self._synth_generator = fold_generator

        # SHAP analysis
        shap_analyzer = None
        if analyze_shap and self._synth_data_cached is not None:
            calibration_weights = bpr_calibrator.compute_weights_for_samples(y_synth)

            if calibration_weights is not None and len(calibration_weights) > 0:

                y_real_values = y_test_proc.values if hasattr(y_test_proc, 'values') else np.array(y_test_proc)

                shap_analyzer = self.analyze_calibration_weights_with_shap(
                    X_synth=X_synth,
                    y_synth=y_synth,
                    calibration_weights=calibration_weights,
                    X_real=X_test_proc,
                    y_real=y_real_values,
                    plot_types=shap_plot_types,
                    max_display=shap_max_display,
                    verbose=self.verbose
                )

        # Store results
        self.results = {
            'dataset': self.dataset_name,
            'synth_method': self.synth_method,
            'task_type': self.task_type,
            'n_folds': n_folds,
            'M_calibration': M_calibration,
            'n_evaluation_models': self.pool_config.n_eval,
            'fold_results': fold_results,
            'iteration_results': fold_results,  # Backward compatibility
            'uncalibrated_stats': uncalib_stats,
            'calibrated_stats': calib_stats,
            'uncalibrated_spearmans': all_uncalibrated_spearmans,
            'calibrated_spearmans': all_calibrated_spearmans,
            'shap_analyzer': shap_analyzer
        }

        self._last_bpr_calibrator = bpr_calibrator

        if self.verbose:
            print(f"\n{'='*80}")
            print("EXPERIMENT COMPLETE!")
            print(f"{'='*80}")

        return self.results

    def run_kfold_ppi_calibration_experiment(self,
                                             n_folds: int = 5,
                                             M_calibration: Optional[int] = None,
                                             synth_size_multiplier: float = 1.0,
                                             calib_test_ratio: float = 0.2,
                                             tune_synthetic: bool = False,
                                             n_tune_trials: int = 40,
                                             analyze_shap: bool = False,
                                             shap_plot_types: List[str] = ["dot"],
                                             shap_max_display: int = 15,
                                             ppi_use_annotator: bool = False,
                                             ppi_annotator_strategy: str = "best_calib",
                                             ppi_lambda_bounds: Tuple[float, float] = (0.0, 1.0)) -> Dict:
        """
        Main experiment pipeline with K-fold cross-validation using PPI++ calibration.

        PPI++ estimates calibrated risk for each evaluation model using:
        - Synthetic samples (unlabeled proxy)
        - A small labeled real set
        - Optional annotator confidence for variance reduction
        """
        ppi_calibrator = PPICalibration(
            task_type=self.task_type,
            loss_type=self.loss_type,
            lambda_bounds=ppi_lambda_bounds,
            verbose=self.verbose,
        )

        # ============================================================
        # [1] LOAD RAW DATA
        # ============================================================
        if self.verbose:
            print("\n" + "="*80)
            print("K-FOLD PPI CALIBRATION EXPERIMENT")
            print("="*80)
            print(f"\n[1/6] Loading dataset: {self.dataset_name}...")

        df = self.data_loader.load_uci_dataset(self.dataset_name)

        target_col = None
        for col in ['income', 'target', 'class']:
            if col in df.columns:
                target_col = col
                break
        if target_col is None:
            target_col = df.columns[-1]

        X_full = df.drop(columns=[target_col]).copy()
        y_full = df[target_col].copy()

        if self.verbose:
            print(f"   Samples: {len(X_full)}, Features: {X_full.shape[1]}")

        # ============================================================
        # [2] OPTIONAL: TUNE GAN ON REFERENCE SPLIT
        # ============================================================
        if tune_synthetic and self._synthesizer is None:
            if self.verbose:
                print(f"\n[2/6] Tuning GAN hyperparameters...")

            if self.task_type == 'classification':
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE, stratify=y_full
                )
            else:
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )

            X_ref_train_proc, _, y_ref_train_proc, _, _ = self.data_loader.prepare_data(
                X_ref_train, X_ref_test, y_ref_train, y_ref_test, task_type=self.task_type
            )

            if self.task_type == 'classification':
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE, stratify=y_ref_train_proc
                )
            else:
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )

            ref_generator = SyntheticDataGenerator(method=self.synth_method, task_type=self.task_type)
            ref_generator.fit(
                X_train=X_ref_train_proc,
                y_train=y_ref_train_proc,
                X_val=X_ref_val_proc,
                y_val=y_ref_val_proc,
                tune_hyperparams=True,
                n_trials=n_tune_trials,
                quality_metric='swd',
                verbose=self.verbose
            )

            self._best_hyperparams = ref_generator.best_hyperparams
            self._synthesizer = ref_generator.synthesizer
            self._synth_generator = ref_generator

            if self.verbose:
                print(f"   Best hyperparameters: {self._best_hyperparams}")
        else:
            if self.verbose:
                print(f"\n[2/6] Skipping GAN tuning")

        # ============================================================
        # [3] GET ALL MODEL ARCHITECTURES
        # ============================================================
        if self.verbose:
            print(f"\n[3/6] Setting up model architectures...")
            print(
                f"   PPI config: annotator={ppi_use_annotator}, strategy={ppi_annotator_strategy}, "
                f"lambda_bounds={ppi_lambda_bounds}"
            )

        u_eval, u_cal = self._get_architecture_universes()
        n_total_models = len(u_eval) + len(u_cal)
        pool_regime = self._standard_pool_regime()
        _, _, initial_pool_meta = self._build_model_pools(pool_regime, M_calibration, fold_idx=0)
        M_calibration = initial_pool_meta["M_calibration"]

        if self.verbose:
            print(f"   Total: {n_total_models}, H_cal: {M_calibration}, H_eval: {self.pool_config.n_eval}")

        # ============================================================
        # [4] SETUP K-FOLD CROSS-VALIDATION
        # ============================================================
        if self.verbose:
            print(f"\n[4/6] Setting up {n_folds}-fold cross-validation...")

        if self.task_type == 'classification':
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full, y_full)
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full)

        fold_results = []
        all_uncalibrated_spearmans = []
        all_calibrated_spearmans = []

        # ============================================================
        # [5] RUN EXPERIMENT FOR EACH FOLD
        # ============================================================
        if self.verbose:
            print(f"\n[5/6] Running {n_folds}-fold experiment...")

        for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"FOLD {fold_idx + 1}/{n_folds}")
                print(f"{'='*70}")

            # Split data
            X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
            y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
            X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
            y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

            X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = self.data_loader.prepare_data(
                X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=self.task_type
            )

            if self.verbose:
                print(f"   D_train size: {len(X_train_fold_proc)}")
                print(f"   D_test size: {len(X_test_proc)}")

            # Split for calibration
            if self.task_type == 'classification':
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx,
                    stratify=y_train_fold_proc
                )
            else:
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx
                )

            # Build role-disjoint architecture pools for this fold.
            architectures_M_test, architectures_M_train, pool_meta = self._build_model_pools(
                pool_regime, M_calibration, fold_idx
            )

            m_train_names = [a.name for a in architectures_M_train]
            m_test_names = [a.name for a in architectures_M_test]

            if self.verbose:
                print(f"   M_train models: {m_train_names[:3]}... ({len(m_train_names)} total)")
                print(f"   M_test models: {m_test_names[:3]}... ({len(m_test_names)} total)")

            # Train generative model
            if self.verbose:
                print(f"   Training {self.synth_method}...")

            fold_generator = self._train_generative_model_for_fold(
                X_train_fold_proc, y_train_fold_proc,
                use_cached_hyperparams=(self._best_hyperparams is not None)
            )

            # Generate synthetic data
            n_synth = int(len(X_test_proc) * synth_size_multiplier)
            X_synth, y_synth = fold_generator.generate(n_samples=n_synth)

            if self.task_type == 'classification':
                y_synth = y_synth.astype(int)
            else:
                y_synth = y_synth.astype(float)

            # Train M_train models if annotator is needed
            trained_m_train_models = []
            pool_meta["h_cal_trained"] = bool(ppi_use_annotator)
            if ppi_use_annotator:
                for config in architectures_M_train:
                    model = self._train_pool_model(config, X_train_calib, y_train_calib, "calibration", fold_idx)
                    trained_m_train_models.append(model)

            annotator_model = None
            if ppi_use_annotator and self.task_type == 'classification':
                if ppi_annotator_strategy not in {"best_calib", "first"}:
                    raise ValueError(
                        "ppi_annotator_strategy must be 'best_calib' or 'first' for classification."
                    )

                if ppi_annotator_strategy == "first":
                    for model in trained_m_train_models:
                        if hasattr(model, "predict_proba"):
                            annotator_model = model
                            break
                else:
                    best_loss = np.inf
                    for model in trained_m_train_models:
                        if not hasattr(model, "predict_proba"):
                            continue
                        eval_result = self.model_selector.evaluate_model(model, X_test_calib, y_test_calib)
                        if eval_result["loss"] < best_loss:
                            best_loss = eval_result["loss"]
                            annotator_model = model

                if annotator_model is None and self.verbose:
                    print("   PPI annotator not available; falling back to loss-based E_hat.")
            elif ppi_use_annotator and self.verbose:
                print("   PPI annotator only supported for classification; ignoring.")

            # Train M_test models
            trained_m_test_models = []
            for config in architectures_M_test:
                model = self._train_pool_model(config, X_train_fold_proc, y_train_fold_proc, "evaluation", fold_idx)
                trained_m_test_models.append(model)

            # Compute losses
            fold_real_losses = []
            fold_synth_losses = []
            fold_calib_losses = []
            fold_model_names = []
            fold_ppi_lambdas = []

            fold_per_sample_real = []
            fold_per_sample_synth = []
            fold_per_sample_calib = []

            for config, model in zip(architectures_M_test, trained_m_test_models):
                real_eval = self.model_selector.evaluate_model(model, X_test_proc, y_test_proc)
                synth_eval = self.model_selector.evaluate_model(model, X_synth, y_synth)
                calib_loss = ppi_calibrator.evaluate_calibrated_loss(
                    model,
                    X_synth,
                    y_synth,
                    X_test_calib,
                    y_test_calib,
                    annotator_model=annotator_model,
                )

                fold_real_losses.append(real_eval['loss'])
                fold_synth_losses.append(synth_eval['loss'])
                fold_calib_losses.append(calib_loss)
                fold_model_names.append(config.name)
                fold_ppi_lambdas.append(ppi_calibrator.last_lambda)

                per_sample_real = ppi_calibrator._compute_sample_losses(model, X_test_proc, y_test_proc)
                per_sample_synth = ppi_calibrator._compute_sample_losses(model, X_synth, y_synth)

                fold_per_sample_real.append(per_sample_real)
                fold_per_sample_synth.append(per_sample_synth)
                fold_per_sample_calib.append(None)

            fold_real_losses = np.array(fold_real_losses)
            fold_synth_losses = np.array(fold_synth_losses)
            fold_calib_losses = np.array(fold_calib_losses)

            # Compute correlations
            uncalib_spearman, uncalib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_synth_losses
            )
            calib_spearman, calib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_calib_losses
            )

            all_uncalibrated_spearmans.append(uncalib_spearman)
            all_calibrated_spearmans.append(calib_spearman)

            # Rank preservation analysis
            rank_analysis_uncalib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_synth_losses
            )
            rank_analysis_calib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_calib_losses
            )

            # Store fold results
            fold_result = {
                'fold': fold_idx + 1,
                'n_train_calib': len(X_train_calib),
                'n_test_calib': len(X_test_calib),
                'n_test': len(X_test_proc),
                'n_synth': n_synth,
                'm_train_architectures': m_train_names,
                'm_test_architectures': m_test_names,
                'real_losses': fold_real_losses,
                'synth_losses': fold_synth_losses,
                'calibrated_synth_losses': fold_calib_losses,
                'uncalibrated_spearman': uncalib_spearman,
                'uncalibrated_pvalue': uncalib_pvalue,
                'calibrated_spearman': calib_spearman,
                'calibrated_pvalue': calib_pvalue,
                'rank_analysis_uncalibrated': rank_analysis_uncalib,
                'rank_analysis_calibrated': rank_analysis_calib,
                'model_names': fold_model_names,
                'per_sample_real_losses': fold_per_sample_real,
                'per_sample_synth_losses': fold_per_sample_synth,
                'per_sample_calibrated_losses': fold_per_sample_calib,
                'weights': None,
                'ppi_lambdas': fold_ppi_lambdas,
            }
            self._attach_pool_metadata(
                fold_result, pool_meta, architectures_M_test, architectures_M_train,
                fold_real_losses, fold_synth_losses, fold_calib_losses,
            )
            fold_results.append(fold_result)

            if self.verbose:
                print(f"\n   Uncalibrated ρ: {uncalib_spearman:.3f}")
                print(f"   Calibrated ρ:   {calib_spearman:.3f} ({calib_spearman - uncalib_spearman:+.3f})")

        # ============================================================
        # [6] AGGREGATE RESULTS
        # ============================================================
        if self.verbose:
            print(f"\n[6/6] Computing aggregate statistics...")

        uncalib_stats = self.ci_estimator.aggregate_ci_from_samples(all_uncalibrated_spearmans)
        calib_stats = self.ci_estimator.aggregate_ci_from_samples(all_calibrated_spearmans)

        if self.verbose:
            print(f"\n{'='*80}")
            print(f"AGGREGATE RESULTS ({n_folds} folds)")
            print(f"{'='*80}")
            print(f"Uncalibrated: {uncalib_stats['mean']:.3f} ± {uncalib_stats['std']:.3f}")
            print(f"  95% CI: [{uncalib_stats['ci_lower']:.3f}, {uncalib_stats['ci_upper']:.3f}]")
            print(f"Calibrated:   {calib_stats['mean']:.3f} ± {calib_stats['std']:.3f}")
            print(f"  95% CI: [{calib_stats['ci_lower']:.3f}, {calib_stats['ci_upper']:.3f}]")

        # Cache data
        self.xreal = X_test_proc
        self.yreal = y_test_proc
        self.xsynth = X_synth
        self.ysynth = y_synth
        self._synth_data_cached = (X_synth, y_synth)

        if self._synthesizer is None and fold_generator is not None:
            if hasattr(fold_generator, 'synthesizer') and fold_generator.synthesizer is not None:
                self._synthesizer = fold_generator.synthesizer
            elif hasattr(fold_generator, '_tabpfgen') and fold_generator._tabpfgen is not None:
                self._synthesizer = fold_generator
            elif hasattr(fold_generator, '_tabddpm_plugin') and fold_generator._tabddpm_plugin is not None:
                self._synthesizer = fold_generator
            else:
                self._synthesizer = fold_generator
            self._synth_generator = fold_generator

        shap_analyzer = None
        if analyze_shap and self.verbose:
            print("PPI calibration does not produce sample weights; SHAP analysis is skipped.")

        # Store results
        self.results = {
            'dataset': self.dataset_name,
            'synth_method': self.synth_method,
            'task_type': self.task_type,
            'n_folds': n_folds,
            'M_calibration': M_calibration,
            'n_evaluation_models': self.pool_config.n_eval,
            'fold_results': fold_results,
            'iteration_results': fold_results,  # Backward compatibility
            'uncalibrated_stats': uncalib_stats,
            'calibrated_stats': calib_stats,
            'uncalibrated_spearmans': all_uncalibrated_spearmans,
            'calibrated_spearmans': all_calibrated_spearmans,
            'shap_analyzer': shap_analyzer,
        }

        self._last_ppi_calibrator = ppi_calibrator

        if self.verbose:
            print(f"\n{'='*80}")
            print("EXPERIMENT COMPLETE!")
            print(f"{'='*80}")

        return self.results

    def run_kfold_density_calibration_experiment(self,
                                                 n_folds: int = 5,
                                                 M_calibration: Optional[int] = None,
                                                 synth_size_multiplier: float = 1.0,
                                                 calib_test_ratio: float = 0.2,
                                                 tune_synthetic: bool = False,
                                                 n_tune_trials: int = 40,
                                                 analyze_shap: bool = True,
                                                 shap_plot_types: List[str] = ["dot"],
                                                 shap_max_display: int = 15) -> Dict:
        """
        Main experiment pipeline with K-fold cross-validation using density calibration.

        Pipeline for each fold:

        1. Split data: D_train (fold train), D_test (fold test)
        2. Further split D_train -> D_train_calib, D_test_calib
        3. Fit preprocessing on D_train_calib, apply to D_test_calib and D_test
        4. Train generative model on D_train_calib (fixed hyperparams)
        5. Split all architectures -> M_train (calibration), M_test (evaluation)
        6. Generate D_synth_test (size = len(D_test))
        7. Estimate density-ratio weights using D_test_calib vs D_synth_test
        8. For M_test: compute losses on D_test, D_synth (uncalibrated), D_synth (calibrated)
        9. Compute Spearman correlation for uncalibrated and calibrated rankings

        Args:
            n_folds: Number of cross-validation folds
            M_calibration: Number of models reserved for calibration (not used by density ratio)
            synth_size_multiplier: Multiplier for synthetic data size
            calib_test_ratio: Ratio of train data for calibration test
            tune_synthetic: Whether to tune GAN hyperparameters
            n_tune_trials: Number of Optuna trials for tuning
            analyze_shap: Whether to perform SHAP analysis
            shap_plot_types: SHAP plot types
            shap_max_display: Max features for SHAP plots

        Returns:
            Dictionary with comprehensive experiment results
        """

        # ============================================================
        # [1] LOAD RAW DATA
        # ============================================================
        if self.verbose:
            print("\n" + "="*80)
            print("K-FOLD DENSITY CALIBRATION EXPERIMENT")
            print("="*80)
            print(f"\n[1/6] Loading dataset: {self.dataset_name}...")

        df = self.data_loader.load_uci_dataset(self.dataset_name)

        target_col = None
        for col in ['income', 'target', 'class']:
            if col in df.columns:
                target_col = col
                break
        if target_col is None:
            target_col = df.columns[-1]

        X_full = df.drop(columns=[target_col]).copy()
        y_full = df[target_col].copy()

        if self.verbose:
            print(f"   Samples: {len(X_full)}, Features: {X_full.shape[1]}")

        # ============================================================
        # [2] OPTIONAL: TUNE GAN ON REFERENCE SPLIT
        # ============================================================
        if tune_synthetic and self._synthesizer is None:
            if self.verbose:
                print(f"\n[2/6] Tuning GAN hyperparameters...")

            if self.task_type == 'classification':
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE, stratify=y_full
                )
            else:
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )

            X_ref_train_proc, _, y_ref_train_proc, _, _ = self.data_loader.prepare_data(
                X_ref_train, X_ref_test, y_ref_train, y_ref_test, task_type=self.task_type
            )

            if self.task_type == 'classification':
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE, stratify=y_ref_train_proc
                )
            else:
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )

            ref_generator = SyntheticDataGenerator(method=self.synth_method, task_type=self.task_type)
            ref_generator.fit(
                X_train=X_ref_train_proc,
                y_train=y_ref_train_proc,
                X_val=X_ref_val_proc,
                y_val=y_ref_val_proc,
                tune_hyperparams=True,
                n_trials=n_tune_trials,
                quality_metric='swd',
                verbose=self.verbose
            )

            self._best_hyperparams = ref_generator.best_hyperparams
            self._synthesizer = ref_generator.synthesizer
            self._synth_generator = ref_generator

            if self.verbose:
                print(f"   Best hyperparameters: {self._best_hyperparams}")
        else:
            if self.verbose:
                print(f"\n[2/6] Skipping GAN tuning")

        # ============================================================
        # [3] GET ALL MODEL ARCHITECTURES
        # ============================================================
        if self.verbose:
            print(f"\n[3/6] Setting up model architectures...")
            print(
                f"   Density config: method={self.density_method}, "
                f"n_estimators={self.density_xgb_n_estimators}, "
                f"max_depth={self.density_xgb_max_depth}, "
                f"learning_rate={self.density_xgb_learning_rate}"
            )

        u_eval, u_cal = self._get_architecture_universes()
        n_total_models = len(u_eval) + len(u_cal)
        pool_regime = self._standard_pool_regime()
        _, _, initial_pool_meta = self._build_model_pools(pool_regime, M_calibration, fold_idx=0)
        M_calibration = initial_pool_meta["M_calibration"]

        if self.verbose:
            print(f"   Total: {n_total_models}, H_cal: {M_calibration}, H_eval: {self.pool_config.n_eval}")

        # ============================================================
        # [4] SETUP K-FOLD CROSS-VALIDATION
        # ============================================================
        if self.verbose:
            print(f"\n[4/6] Setting up {n_folds}-fold cross-validation...")

        if self.task_type == 'classification':
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full, y_full)
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full)

        fold_results = []
        all_uncalibrated_spearmans = []
        all_calibrated_spearmans = []

        # ============================================================
        # [5] RUN EXPERIMENT FOR EACH FOLD
        # ============================================================
        if self.verbose:
            print(f"\n[5/6] Running {n_folds}-fold experiment...")

        for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"FOLD {fold_idx + 1}/{n_folds}")
                print(f"{'='*70}")
            
            density_calibrator = SyntheticDensityCalibration(
            method=self.density_method,
            xgb_n_estimators=self.density_xgb_n_estimators,
            xgb_max_depth=self.density_xgb_max_depth,
            xgb_learning_rate=self.density_xgb_learning_rate,
            xgb_subsample=self.density_xgb_subsample,
            xgb_colsample_bytree=self.density_xgb_colsample_bytree,
            xgb_reg_lambda=self.density_xgb_reg_lambda,
            xgb_reg_alpha=self.density_xgb_reg_alpha,
            xgb_tree_method=self.density_xgb_tree_method,
            xgb_n_jobs=self.density_xgb_n_jobs,
            random_state=self.density_random_state,
            verbose=self.verbose,
            task_type=self.task_type,
            loss_type=self.loss_type
        )

            # Split data
            X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
            y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
            X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
            y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

            X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = self.data_loader.prepare_data(
                X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=self.task_type
            )

            if self.verbose:
                print(f"   D_train size: {len(X_train_fold_proc)}")
                print(f"   D_test size: {len(X_test_proc)}")

            # Split for calibration
            if self.task_type == 'classification':
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx,
                    stratify=y_train_fold_proc
                )
            else:
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx
                )

            # Build role-disjoint architecture pools for this fold.
            architectures_M_test, architectures_M_train, pool_meta = self._build_model_pools(
                pool_regime, M_calibration, fold_idx
            )

            m_train_names = [a.name for a in architectures_M_train]
            m_test_names = [a.name for a in architectures_M_test]

            if self.verbose:
                print(f"   M_train models: {m_train_names[:3]}... ({len(m_train_names)} total)")
                print(f"   M_test models: {m_test_names[:3]}... ({len(m_test_names)} total)")

            # Train generative model
            if self.verbose:
                print(f"   Training {self.synth_method}...")

            fold_generator = self._train_generative_model_for_fold(
                X_train_fold_proc, y_train_fold_proc,
                use_cached_hyperparams=(self._best_hyperparams is not None)
            )

            # Generate synthetic data
            n_synth = int(len(X_test_proc) * synth_size_multiplier)
            X_synth, y_synth = fold_generator.generate(n_samples=n_synth)
            X_synth_calib, y_synth_calib = fold_generator.generate(n_samples=n_synth)

            if self.task_type == 'classification':
                y_synth = y_synth.astype(int)
            else:
                y_synth = y_synth.astype(float)

            pool_meta["h_cal_trained"] = False

            # Fit density calibrator
            density_calibrator.fit(
                X_real=X_test_calib,
                X_synth=X_synth_calib
            )
            fold_weights = density_calibrator.compute_weights_for_samples()

            # Train M_test models
            trained_m_test_models = []
            for config in architectures_M_test:
                model = self._train_pool_model(config, X_train_fold_proc, y_train_fold_proc, "evaluation", fold_idx)
                trained_m_test_models.append(model)

            # Compute losses
            fold_real_losses = []
            fold_synth_losses = []
            fold_calib_losses = []
            fold_model_names = []

            fold_per_sample_real = []
            fold_per_sample_synth = []
            fold_per_sample_calib = []

            for config, model in zip(architectures_M_test, trained_m_test_models):
                real_eval = self.model_selector.evaluate_model(model, X_test_proc, y_test_proc)
                synth_eval = self.model_selector.evaluate_model(model, X_synth, y_synth)
                calib_loss = density_calibrator.evaluate_calibrated_loss(model, X_synth, y_synth)

                fold_real_losses.append(real_eval['loss'])
                fold_synth_losses.append(synth_eval['loss'])
                fold_calib_losses.append(calib_loss)
                fold_model_names.append(config.name)

                per_sample_real = density_calibrator._compute_sample_losses(model, X_test_proc, y_test_proc)
                per_sample_synth = density_calibrator._compute_sample_losses(model, X_synth, y_synth)
                per_sample_calib = per_sample_synth * fold_weights * n_synth

                fold_per_sample_real.append(per_sample_real)
                fold_per_sample_synth.append(per_sample_synth)
                fold_per_sample_calib.append(per_sample_calib)

            fold_real_losses = np.array(fold_real_losses)
            fold_synth_losses = np.array(fold_synth_losses)
            fold_calib_losses = np.array(fold_calib_losses)

            # Compute correlations
            uncalib_spearman, uncalib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_synth_losses
            )
            calib_spearman, calib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_calib_losses
            )

            all_uncalibrated_spearmans.append(uncalib_spearman)
            all_calibrated_spearmans.append(calib_spearman)

            # Rank preservation analysis
            rank_analysis_uncalib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_synth_losses
            )
            rank_analysis_calib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_calib_losses
            )

            # Store fold results
            fold_result = {
                'fold': fold_idx + 1,
                'n_train_calib': len(X_train_calib),
                'n_test_calib': len(X_test_calib),
                'n_test': len(X_test_proc),
                'n_synth': n_synth,
                'm_train_architectures': m_train_names,
                'm_test_architectures': m_test_names,
                'real_losses': fold_real_losses,
                'synth_losses': fold_synth_losses,
                'calibrated_synth_losses': fold_calib_losses,
                'uncalibrated_spearman': uncalib_spearman,
                'uncalibrated_pvalue': uncalib_pvalue,
                'calibrated_spearman': calib_spearman,
                'calibrated_pvalue': calib_pvalue,
                'rank_analysis_uncalibrated': rank_analysis_uncalib,
                'rank_analysis_calibrated': rank_analysis_calib,
                'model_names': fold_model_names,
                'per_sample_real_losses': fold_per_sample_real,
                'per_sample_synth_losses': fold_per_sample_synth,
                'per_sample_calibrated_losses': fold_per_sample_calib,
                'weights': fold_weights
            }
            self._attach_pool_metadata(
                fold_result, pool_meta, architectures_M_test, architectures_M_train,
                fold_real_losses, fold_synth_losses, fold_calib_losses,
            )
            fold_results.append(fold_result)

            if self.verbose:
                print(f"\n   Uncalibrated ρ: {uncalib_spearman:.3f}")
                print(f"   Calibrated ρ:   {calib_spearman:.3f} ({calib_spearman - uncalib_spearman:+.3f})")

        # ============================================================
        # [6] AGGREGATE RESULTS
        # ============================================================
        if self.verbose:
            print(f"\n[6/6] Computing aggregate statistics...")

        uncalib_stats = self.ci_estimator.aggregate_ci_from_samples(all_uncalibrated_spearmans)
        calib_stats = self.ci_estimator.aggregate_ci_from_samples(all_calibrated_spearmans)

        if self.verbose:
            print(f"\n{'='*80}")
            print(f"AGGREGATE RESULTS ({n_folds} folds)")
            print(f"{'='*80}")
            print(f"Uncalibrated: {uncalib_stats['mean']:.3f} ± {uncalib_stats['std']:.3f}")
            print(f"  95% CI: [{uncalib_stats['ci_lower']:.3f}, {uncalib_stats['ci_upper']:.3f}]")
            print(f"Calibrated:   {calib_stats['mean']:.3f} ± {calib_stats['std']:.3f}")
            print(f"  95% CI: [{calib_stats['ci_lower']:.3f}, {calib_stats['ci_upper']:.3f}]")

        # Cache data
        self.xreal = X_test_proc
        self.yreal = y_test_proc
        self.xsynth = X_synth
        self.ysynth = y_synth
        self._synth_data_cached = (X_synth, y_synth)

        if self._synthesizer is None and fold_generator is not None:
            # Store the underlying synthesizer for SDK methods (CTGAN, TVAE, GaussianCopula)
            if hasattr(fold_generator, 'synthesizer') and fold_generator.synthesizer is not None:
                self._synthesizer = fold_generator.synthesizer
            # For TabPFGen, store the generator itself
            elif hasattr(fold_generator, '_tabpfgen') and fold_generator._tabpfgen is not None:
                self._synthesizer = fold_generator
            # For TabDDPM, store the plugin
            elif hasattr(fold_generator, '_tabddpm_plugin') and fold_generator._tabddpm_plugin is not None:
                self._synthesizer = fold_generator
            else:
                # Fallback: store the whole generator
                self._synthesizer = fold_generator
            self._synth_generator = fold_generator

        # SHAP analysis
        shap_analyzer = None
        if analyze_shap and self._synth_data_cached is not None:
            calibration_weights = density_calibrator.compute_weights_for_samples()

            if calibration_weights is not None and len(calibration_weights) > 0:

                y_real_values = y_test_proc.values if hasattr(y_test_proc, 'values') else np.array(y_test_proc)

                shap_analyzer = self.analyze_calibration_weights_with_shap(
                    X_synth=X_synth,
                    y_synth=y_synth,
                    calibration_weights=calibration_weights,
                    X_real=X_test_proc,
                    y_real=y_real_values,
                    plot_types=shap_plot_types,
                    max_display=shap_max_display,
                    verbose=self.verbose
                )

        # Store results
        self.results = {
            'dataset': self.dataset_name,
            'synth_method': self.synth_method,
            'task_type': self.task_type,
            'n_folds': n_folds,
            'M_calibration': M_calibration,
            'n_evaluation_models': self.pool_config.n_eval,
            'fold_results': fold_results,
            'iteration_results': fold_results,  # Backward compatibility
            'uncalibrated_stats': uncalib_stats,
            'calibrated_stats': calib_stats,
            'uncalibrated_spearmans': all_uncalibrated_spearmans,
            'calibrated_spearmans': all_calibrated_spearmans,
            'shap_analyzer': shap_analyzer
        }

        self._last_density_calibrator = density_calibrator

        if self.verbose:
            print(f"\n{'='*80}")
            print("EXPERIMENT COMPLETE!")
            print(f"{'='*80}")

        return self.results
    
    def run_kfold_loss_sort_calibration_experiment(self,
                                          n_folds: int = 5,
                                          M_calibration: Optional[int] = None,
                                          synth_size_multiplier: float = 1.0,
                                          calib_test_ratio: float = 0.2,
                                          tune_synthetic: bool = False,
                                          n_tune_trials: int = 40,
                                          analyze_shap: bool = True,
                                          shap_plot_types: List[str] = ["dot"],
                                          shap_max_display: int = 15,
                                          setting: int = 1,
                                          var: bool = False) -> Dict:
        """
        Main experiment pipeline with K-fold cross-validation.
        
        Pipeline for each fold:

        1. Split data: D_train (fold train), D_test (fold test)
        2. Further split D_train -> D_train_calib, D_test_calib
        3. Fit preprocessing on D_train_calib, apply to D_test_calib and D_test
        4. Train generative model on D_train_calib (fixed hyperparams)
        5. Split all architectures -> M_train (calibration), M_test (evaluation)
        6. Train M_train and M_test models on D_train_calib
        7. Generate D_synth_test (size = len(D_test))
        8. Compute losses for M_train on D_test_calib, train calibrator
        9. For M_test: compute losses on D_test, D_synth (uncalibrated), D_synth (calibrated)
        10. Compute Spearman correlation for uncalibrated and calibrated rankings

        Args:
            n_folds: Number of cross-validation folds
            M_calibration: Number of models for calibration
            synth_size_multiplier: Multiplier for synthetic data size
            calib_test_ratio: Ratio of train data for calibration test
            tune_synthetic: Whether to tune GAN hyperparameters
            n_tune_trials: Number of Optuna trials for tuning
            analyze_shap: Whether to perform SHAP analysis
            shap_plot_types: SHAP plot types
            shap_max_display: Max features for SHAP plots
            
        Returns:
            Dictionary with comprehensive experiment results
        """
        # ============================================================
        # [1] LOAD RAW DATA
        # ============================================================
        if self.verbose:
            print("\n" + "="*80)
            print("K-FOLD CALIBRATION EXPERIMENT")
            print("="*80)
            print(f"\n[1/6] Loading dataset: {self.dataset_name}...")
        
        df = self.data_loader.load_uci_dataset(self.dataset_name)
        
        target_col = None
        for col in ['income', 'target', 'class']:
            if col in df.columns:
                target_col = col
                break
        if target_col is None:
            target_col = df.columns[-1]
        
        X_full = df.drop(columns=[target_col]).copy()
        y_full = df[target_col].copy()
        
        if self.verbose:
            print(f"   Samples: {len(X_full)}, Features: {X_full.shape[1]}")
        
        # ============================================================
        # [2] OPTIONAL: TUNE GAN ON REFERENCE SPLIT
        # ============================================================
        if tune_synthetic and self._synthesizer is None:
            if self.verbose:
                print(f"\n[2/6] Tuning GAN hyperparameters...")
            
            if self.task_type == 'classification':
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE, stratify=y_full
                )
            else:
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )
            
            X_ref_train_proc, _, y_ref_train_proc, _, _ = self.data_loader.prepare_data(
                X_ref_train, X_ref_test, y_ref_train, y_ref_test, task_type=self.task_type
            )

            if self.task_type == 'classification':
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, 
                    random_state=CV_RANDOM_STATE, stratify=y_ref_train_proc
                )
            else:
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )
            
            ref_generator = SyntheticDataGenerator(method=self.synth_method, task_type=self.task_type)
            ref_generator.fit(
                X_train=X_ref_train_proc,
                y_train=y_ref_train_proc,
                X_val=X_ref_val_proc,
                y_val=y_ref_val_proc,
                tune_hyperparams=True,
                n_trials=n_tune_trials,
                quality_metric='swd',
                verbose=self.verbose
            )
            
            self._best_hyperparams = ref_generator.best_hyperparams
            self._synthesizer = ref_generator.synthesizer
            self._synth_generator = ref_generator
            
            if self.verbose:
                print(f"   Best hyperparameters: {self._best_hyperparams}")
        else:
            if self.verbose:
                print(f"\n[2/6] Skipping GAN tuning")
        
        # ============================================================
        # [3] GET ALL MODEL ARCHITECTURES
        # ============================================================
        if self.verbose:
            print(f"\n[3/6] Setting up model architectures...")
        
        u_eval, u_cal = self._get_architecture_universes()
        n_total_models = len(u_eval) + len(u_cal)
        pool_regime = self._standard_pool_regime()
        M_calibration, cal_candidates = self._loss_sort_candidates(pool_regime, M_calibration)
        self._build_model_pools(pool_regime, 1, fold_idx=0)
        
        if self.verbose:
            print(f"   Total: {n_total_models}, H_cal: {M_calibration}, H_eval: {self.pool_config.n_eval}")
        
        # ============================================================
        # [4] SETUP K-FOLD CROSS-VALIDATION
        # ============================================================
        if self.verbose:
            print(f"\n[4/6] Setting up {n_folds}-fold cross-validation...")
        
        if self.task_type == 'classification':
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full, y_full)
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full)
        
        fold_results = []
        all_uncalibrated_spearmans = []
        all_calibrated_spearmans = []
        
        # ============================================================
        # [5] RUN EXPERIMENT FOR EACH FOLD
        # ============================================================
        if self.verbose:
            print(f"\n[5/6] Running {n_folds}-fold experiment...")
        
        for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"FOLD {fold_idx + 1}/{n_folds}")
                print(f"{'='*70}")
            
            # Split data
            X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
            y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
            X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
            y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

            X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = self.data_loader.prepare_data(
                X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=self.task_type
            )

            if self.verbose:
                print(f"   D_train size: {len(X_train_fold_proc)}")
                print(f"   D_test size: {len(X_test_proc)}")
            
            # Split for calibration
            if self.task_type == 'classification':
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx,
                    stratify=y_train_fold_proc
                )
            else:
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx
                )

            h_eval_architectures, _, pool_meta = self._build_model_pools(
                pool_regime, 1, fold_idx
            )

            # Loss-sort deliberately scores U_cal candidates before selecting H_cal.
            real_losses = {}
            trained_all_models  = {}
            
            for config in cal_candidates:
                model = self._train_pool_model(config, X_train_calib, y_train_calib, "calibration", fold_idx)
                
                if var==True:
                    real_losses[config.name] = self.calibrator._compute_real_var(model, X_test_calib, y_test_calib)
                else:
                    real_losses[config.name] = self.calibrator._compute_real_loss(model, X_test_calib, y_test_calib)

                trained_all_models [config.name] = model
            
            tie_rng = np.random.default_rng(pool_meta["cal_seed"])
            tie_breakers = {name: tie_rng.random() for name in real_losses}
            ordered_names = sorted(real_losses, key=lambda name: (real_losses[name], tie_breakers[name]))

            head_num = M_calibration // 2
            tail_num = M_calibration - head_num

            if setting == 1:
                m_train_names = ordered_names[:head_num] + ordered_names[-tail_num:]
            elif setting == 2:
                m_train_names = ordered_names[:M_calibration]
            elif setting == 3:
                m_train_names = ordered_names[-M_calibration:]
            else:
                raise ValueError(f"Unknown loss-sort setting '{setting}'. Expected 1, 2, or 3.")

            if pool_regime.startswith("lofo_eval("):
                excluded_family = pool_regime[len("lofo_eval("):-1]
                selected_candidates = {a.name for a in cal_candidates if a.name in m_train_names}
                if not any(a.family == excluded_family and a.name in selected_candidates for a in cal_candidates):
                    required_name = next(name for name in ordered_names if next(
                        a.family for a in cal_candidates if a.name == name
                    ) == excluded_family)
                    replacement_idx = 0 if setting == 3 else -1
                    m_train_names[replacement_idx] = required_name

            architectures_M_train = [c for c in cal_candidates if c.name in set(m_train_names)]
            architectures_M_test = h_eval_architectures
            m_train_names = [a.name for a in architectures_M_train]
            m_test_names = [a.name for a in architectures_M_test]
            pool_meta["h_cal_ids"] = [a.stable_id for a in architectures_M_train]
            pool_meta["M_calibration"] = len(architectures_M_train)
            pool_meta["excluded_family"] = (
                pool_regime[len("lofo_eval("):-1]
                if pool_regime.startswith("lofo_eval(")
                else pool_regime[len("lofo_cal("):-1]
                if pool_regime.startswith("lofo_cal(")
                else None
            )
            pool_meta["extra_trained_cal_ids"] = [
                a.stable_id for a in cal_candidates if a.stable_id not in set(pool_meta["h_cal_ids"])
            ]
            pool_meta["loss_sort_candidate_training_seeds"] = {
                architecture.stable_id: self._pool_model_seed(
                    architecture, "calibration", fold_idx
                )
                for architecture in cal_candidates
            }
            assert_disjoint_pools(architectures_M_test, architectures_M_train)
            
            if self.verbose:
                print(f"   M_train models: {m_train_names[:3]}... ({len(m_train_names)} total)")
                print(f"   M_test models: {m_test_names[:3]}... ({len(m_test_names)} total)")
            
            # Train generative model
            if self.verbose:
                print(f"   Training {self.synth_method}...")
            
            fold_generator = self._train_generative_model_for_fold(
                X_train_fold_proc, y_train_fold_proc,
                use_cached_hyperparams=(self._best_hyperparams is not None)
            )
            
            # Generate synthetic data
            n_synth = int(len(X_test_proc) * synth_size_multiplier)
            X_synth, y_synth = fold_generator.generate(n_samples=n_synth)
            
            if self.task_type == 'classification':
                y_synth = y_synth.astype(int)
            else:
                y_synth = y_synth.astype(float)
            
            # Fit calibrator
            self.calibrator.fit(
                calibration_models=[trained_all_models[name] for name in m_train_names],
                X_synth=X_synth,
                y_synth=y_synth,
                X_real_val=X_test_calib,
                y_real_val=y_test_calib
            )
            
            # Train M_test models
            trained_m_test_models = [self._train_pool_model(config, X_train_fold_proc, y_train_fold_proc, "evaluation", fold_idx)
                for config in architectures_M_test
            ]
            
            # Compute losses
            fold_real_losses = []
            fold_synth_losses = []
            fold_calib_losses = []
            fold_model_names = []

            fold_per_sample_real = []
            fold_per_sample_synth = []
            fold_per_sample_calib = []
            
            for name, model in zip(m_test_names, trained_m_test_models):
                real_eval = self.model_selector.evaluate_model(model, X_test_proc, y_test_proc)
                synth_eval = self.model_selector.evaluate_model(model, X_synth, y_synth)
                calib_loss = self.calibrator.evaluate_calibrated_loss(model, X_synth, y_synth)
                
                fold_real_losses.append(real_eval['loss'])
                fold_synth_losses.append(synth_eval['loss'])
                fold_calib_losses.append(calib_loss)
                fold_model_names.append(name)

                per_sample_real = self.calibrator._compute_sample_losses(model, X_test_proc, y_test_proc)
                per_sample_synth = self.calibrator._compute_sample_losses(model, X_synth, y_synth)
                per_sample_calib = per_sample_synth * self.calibrator.weights * n_synth

                fold_per_sample_real.append(per_sample_real)
                fold_per_sample_synth.append(per_sample_synth)
                fold_per_sample_calib.append(per_sample_calib)
            
            fold_real_losses = np.array(fold_real_losses)
            fold_synth_losses = np.array(fold_synth_losses)
            fold_calib_losses = np.array(fold_calib_losses)
            
            # Compute correlations
            uncalib_spearman, uncalib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_synth_losses
            )
            calib_spearman, calib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_calib_losses
            )
            
            all_uncalibrated_spearmans.append(uncalib_spearman)
            all_calibrated_spearmans.append(calib_spearman)

            # Rank preservation analysis
            rank_analysis_uncalib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_synth_losses
            )
            rank_analysis_calib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_calib_losses
            )
            
            # Store fold results
            fold_result = {
                'fold': fold_idx + 1,
                'n_train_calib': len(X_train_calib),
                'n_test_calib': len(X_test_calib),
                'n_test': len(X_test_proc),
                'n_synth': n_synth,
                'm_train_architectures': m_train_names,
                'm_test_architectures': m_test_names,
                'real_losses': fold_real_losses,
                'synth_losses': fold_synth_losses,
                'calibrated_synth_losses': fold_calib_losses,
                'uncalibrated_spearman': uncalib_spearman,
                'uncalibrated_pvalue': uncalib_pvalue,
                'calibrated_spearman': calib_spearman,
                'calibrated_pvalue': calib_pvalue,
                'rank_analysis_uncalibrated': rank_analysis_uncalib,
                'rank_analysis_calibrated': rank_analysis_calib,
                'model_names': fold_model_names,
                'per_sample_real_losses': fold_per_sample_real,
                'per_sample_synth_losses': fold_per_sample_synth,
                'per_sample_calibrated_losses': fold_per_sample_calib,
                'weights': self.calibrator.weights.copy()
            }
            self._attach_pool_metadata(
                fold_result, pool_meta, architectures_M_test, architectures_M_train,
                fold_real_losses, fold_synth_losses, fold_calib_losses,
            )
            fold_results.append(fold_result)
            
            if self.verbose:
                print(f"\n   Uncalibrated ρ: {uncalib_spearman:.3f}")
                print(f"   Calibrated ρ:   {calib_spearman:.3f} ({calib_spearman - uncalib_spearman:+.3f})")
        
        # ============================================================
        # [6] AGGREGATE RESULTS
        # ============================================================
        if self.verbose:
            print(f"\n[6/6] Computing aggregate statistics...")
        
        uncalib_stats = self.ci_estimator.aggregate_ci_from_samples(all_uncalibrated_spearmans)
        calib_stats = self.ci_estimator.aggregate_ci_from_samples(all_calibrated_spearmans)
        
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"AGGREGATE RESULTS ({n_folds} folds)")
            print(f"{'='*80}")
            print(f"Uncalibrated: {uncalib_stats['mean']:.3f} ± {uncalib_stats['std']:.3f}")
            print(f"  95% CI: [{uncalib_stats['ci_lower']:.3f}, {uncalib_stats['ci_upper']:.3f}]")
            print(f"Calibrated:   {calib_stats['mean']:.3f} ± {calib_stats['std']:.3f}")
            print(f"  95% CI: [{calib_stats['ci_lower']:.3f}, {calib_stats['ci_upper']:.3f}]")
        
        # Cache data
        self.xreal = X_test_proc
        self.yreal = y_test_proc
        self.xsynth = X_synth
        self.ysynth = y_synth
        self._synth_data_cached = (X_synth, y_synth)

        if self._synthesizer is None and fold_generator is not None:
            # Store the underlying synthesizer for SDK methods (CTGAN, TVAE, GaussianCopula)
            if hasattr(fold_generator, 'synthesizer') and fold_generator.synthesizer is not None:
                self._synthesizer = fold_generator.synthesizer
            # For TabPFGen, store the generator itself
            elif hasattr(fold_generator, '_tabpfgen') and fold_generator._tabpfgen is not None:
                self._synthesizer = fold_generator
            # For TabDDPM, store the plugin
            elif hasattr(fold_generator, '_tabddpm_plugin') and fold_generator._tabddpm_plugin is not None:
                self._synthesizer = fold_generator
            else:
                # Fallback: store the whole generator
                self._synthesizer = fold_generator
            self._synth_generator = fold_generator
        
        # SHAP analysis
        shap_analyzer = None
        if analyze_shap and self._synth_data_cached is not None:
            calibration_weights = self.calibrator.compute_weights_for_samples(y_synth)
            
            if calibration_weights is not None and len(calibration_weights) > 0:

                y_real_values = y_test_proc.values if hasattr(y_test_proc, 'values') else np.array(y_test_proc)
                
                shap_analyzer = self.analyze_calibration_weights_with_shap(
                    X_synth=X_synth,
                    y_synth=y_synth,
                    calibration_weights=calibration_weights,
                    X_real=X_test_proc,
                    y_real=y_real_values,
                    plot_types=shap_plot_types,
                    max_display=shap_max_display,
                    verbose=self.verbose
                )

        # Store results
        self.results = {
            'dataset': self.dataset_name,
            'synth_method': self.synth_method,
            'task_type': self.task_type,
            'n_folds': n_folds,
            'M_calibration': M_calibration,
            'n_evaluation_models': self.pool_config.n_eval,
            'fold_results': fold_results,
            'iteration_results': fold_results,  # Backward compatibility
            'uncalibrated_stats': uncalib_stats,
            'calibrated_stats': calib_stats,
            'uncalibrated_spearmans': all_uncalibrated_spearmans,
            'calibrated_spearmans': all_calibrated_spearmans,
            'shap_analyzer': shap_analyzer
        }
        
        if self.verbose:
            print(f"\n{'='*80}")
            print("EXPERIMENT COMPLETE!")
            print(f"{'='*80}")
        
        return self.results
    
    def _get_model_names(self, method_name) -> set:
        """Return set of linear model names for calibration."""
        if self.task_type == 'classification':
            if method_name == 'linear':
                return {
                    'LogReg_L2_C0p01', 'LogReg_L2_C0p1', 'LogReg_L2_C1',
                    'LogReg_L2_C10', 'LogReg_L1_C0p1', 'LogReg_L1_C1',
                    'LogReg_L1_C10', 'LogReg_Elastic_C0p1', 'LogReg_Elastic_C1',
                    'LogReg_Elastic_C10', 'SGD_LogLoss_Alpha1e-5',
                    'SGD_LogLoss_Alpha1e-4', 'SGD_LogLoss_Alpha1e-3',
                    'SGD_LogLoss_L1', 'SGD_LogLoss_Elastic'
                }
            elif method_name == 'ensemble':
                return {
                    'RandomForest_Gini', 'RandomForest_Entropy',
                    'RandomForest_ShallowTrees', 'RandomForest_DeepTrees',
                    'RandomForest_Bootstrap', 'GradientBoosting',
                    'GradientBoosting_Deep', 'HistGradientBoosting',
                    'ExtraTrees', 'ExtraTrees_Entropy',
                    'Bagging_Tree', 'Bagging_LogReg',
                    'AdaBoost_Tree', 'AdaBoost_LogReg', 'AdaBoost_LowLR'
                }
            elif method_name == 'svm':
                return {
                    'SVC_RBF', 'SVC_Poly', 'SVC_Linear', 
                    'SVC_Sigmoid', 'NuSVC'
                }
            elif method_name == 'knn':
                return {
                    'KNN_k3_Uniform', 'KNN_k7_Distance', 'KNN_k15_Uniform',
                    'KNN_L1_k5_Uniform', 'KNN_L1_k10_Distance', 'KNN_Cosine_k10_Distance'
                }
            elif method_name == 'naive bayes':
                return {
                    'GaussianNB_Default', 'GaussianNB_Smooth1e-8', 'BernoulliNB_Alpha1_Bin0',
                    'BernoulliNB_Alpha0p1_Bin05', 'MultinomialNB_Alpha1', 'MultinomialNB_Alpha0p1',
                    'ComplementNB_Alpha1_NoNorm', 'ComplementNB_Alpha1_Norm'
                }
            elif method_name == 'nn':
                return {
                    'MLP_ReLU_Adam_Mid', 'MLP_ReLU_Adam_Deep', 'MLP_ReLU_Adam_Wide',
                    'MLP_ReLU_Adam_Small', 'MLP_Tanh_SGD_Mid', 'MLP_Tanh_SGD_Deep',
                    'MLP_Logistic_Adam', 'MLP_ReLU_LBFGS_Small'
                }
            elif method_name == 'tree':
                return {
                    'DecisionTree_Gini_Full', 'DecisionTree_Gini_Depth10', 'DecisionTree_Entropy_Depth15',
                    'DecisionTree_Gini_RandomSplit', 'ExtraTree_Gini_Deep', 'ExtraTree_Entropy_Shallower',
                    'ExtraTree_Gini_Full_MaxFeatSqrt', 'ExtraTree_Gini_Depth3'
                }

        else:  # regression
            if method_name == 'linear':
                return {
                    'LinearRegression', 'Ridge_Alpha0p01', 'Ridge_Alpha0p1',
                    'Ridge_Alpha1', 'Ridge_Alpha10', 'Ridge_Alpha100',
                    'Ridge_Alpha1000', 'Lasso_Alpha0p0001', 'Lasso_Alpha0p001',
                    'Lasso_Alpha0p01', 'Lasso_Alpha0p1', 'ElasticNet_Alpha0p001',
                    'ElasticNet_Alpha0p01', 'ElasticNet_Alpha0p1', 'ElasticNet_Alpha1'
                }
            elif method_name == 'svm':
                return {
                    'SVR_RBF', 'SVR_Linear', 'SVR_Poly',
                    'NuSVR', 'SVR_RBF_C1_e0p1', 'SVR_RBF_C10_e0p01',
                    'SVR_RBF_C0p1_e0p2', 'LinSVR_C1', 'LinSVR_C0p1_L2Loss',
                    'SVR_Poly_deg2', 'SVR_Poly_deg3_C10', 'NuSVR_RBF_nu0p5'
                }
            elif method_name == 'knn':
                return {
                    'KNN_k3_Uniform', 'KNN_k7_Distance', 'KNN_k15_Uniform',
                    'KNN_L1_k5_Uniform', 'KNN_L1_k10_Distance', 'KNN_Cosine_k10_Distance'
                }
            elif method_name == 'tree':
                return {
                    'DTree_SqErr_Full', 'DTree_SqErr_Shallow', 'DTree_SqErr_Depth15_MaxFeatSqrt',
                    'DTree_AbsErr_Depth15', 'ETree_SqErr_Full', 'ETree_SqErr_Depth10',
                    'ETree_AbsErr_Depth15_MaxFeatSqrt', 'ETree_SqErr_Depth3'
                }
            elif method_name == 'nn':
                return {
                    'MLP_ReLU_Adam_Mid', 'MLP_ReLU_Adam_Deep', 'MLP_ReLU_Adam_Wide',
                    'MLP_ReLU_Adam_Small', 'MLP_Tanh_SGD_Mid', 'MLP_Tanh_SGD_Deep',
                    'MLP_Logistic_Adam', 'MLP_ReLU_LBFGS_Small'
                }

    def run_method_calibration_experiment(self,
                                          n_folds: int = 5,
                                          M: int = 10,
                                          method_name: str = 'linear',
                                          synth_size_multiplier: float = 1.0,
                                          calib_test_ratio: float = 0.2,
                                          tune_synthetic: bool = False,
                                          n_tune_trials: int = 40,
                                          analyze_shap: bool = True,
                                          shap_plot_types: List[str] = ["dot"],
                                          shap_max_display: int = 15) -> Dict:
        """
        Linear-model calibration experiment with K-fold cross-validation.
        
        Uses only linear models for calibration and all non-linear models for evaluation.
        
        Pipeline for each fold:

        1. Split data: D_train (fold train), D_test (fold test)
        2. Further split D_train -> D_train_calib, D_test_calib
        3. Fit preprocessing on D_train_calib, apply to D_test_calib and D_test
        4. Train generative model on D_train_calib (fixed hyperparams)
        5. Split architectures: linear models -> M_train (calibration), non-linear -> M_test (evaluation)
        6. Train M_train and M_test models on D_train_calib
        7. Generate D_synth_test (size = len(D_test))
        8. Compute losses for M_train on D_test_calib, train calibrator
        9. For M_test: compute losses on D_test, D_synth (uncalibrated), D_synth (calibrated)
        10. Compute Spearman correlation for uncalibrated and calibrated rankings

        Args:
            n_folds: Number of cross-validation folds
            synth_size_multiplier: Multiplier for synthetic data size
            calib_test_ratio: Ratio of train data for calibration test
            tune_synthetic: Whether to tune GAN hyperparameters
            n_tune_trials: Number of Optuna trials for tuning
            analyze_shap: Whether to perform SHAP analysis
            shap_plot_types: SHAP plot types
            shap_max_display: Max features for SHAP plots
            
        Returns:
            Dictionary with comprehensive experiment results
        """
        # ============================================================
        # [1] LOAD RAW DATA
        # ============================================================
        if self.verbose:
            print("\n" + "="*80)
            print("LINEAR-MODEL CALIBRATION EXPERIMENT")
            print("="*80)
            print(f"\n[1/6] Loading dataset: {self.dataset_name}...")
        
        df = self.data_loader.load_uci_dataset(self.dataset_name)
        
        target_col = None
        for col in ['income', 'target', 'class']:
            if col in df.columns:
                target_col = col
                break
        if target_col is None:
            target_col = df.columns[-1]
        
        X_full = df.drop(columns=[target_col]).copy()
        y_full = df[target_col].copy()
        
        if self.verbose:
            print(f"   Samples: {len(X_full)}, Features: {X_full.shape[1]}")
        
        # ============================================================
        # [2] OPTIONAL: TUNE GAN ON REFERENCE SPLIT
        # ============================================================
        if tune_synthetic and self._synthesizer is None:
            if self.verbose:
                print(f"\n[2/6] Tuning GAN hyperparameters...")
            
            if self.task_type == 'classification':
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE, stratify=y_full
                )
            else:
                X_ref_train, X_ref_test, y_ref_train, y_ref_test = train_test_split(
                    X_full, y_full, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )
            
            X_ref_train_proc, _, y_ref_train_proc, _, _ = self.data_loader.prepare_data(
                X_ref_train, X_ref_test, y_ref_train, y_ref_test, task_type=self.task_type
            )

            if self.task_type == 'classification':
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, 
                    random_state=CV_RANDOM_STATE, stratify=y_ref_train_proc
                )
            else:
                X_ref_train_proc, X_ref_val_proc, y_ref_train_proc, y_ref_val_proc = train_test_split(
                    X_ref_train_proc, y_ref_train_proc, test_size=calib_test_ratio, random_state=CV_RANDOM_STATE
                )
            
            ref_generator = SyntheticDataGenerator(method=self.synth_method, task_type=self.task_type)
            ref_generator.fit(
                X_train=X_ref_train_proc,
                y_train=y_ref_train_proc,
                X_val=X_ref_val_proc,
                y_val=y_ref_val_proc,
                tune_hyperparams=True,
                n_trials=n_tune_trials,
                quality_metric='swd',
                verbose=self.verbose
            )
            
            self._best_hyperparams = ref_generator.best_hyperparams
            self._synthesizer = ref_generator.synthesizer
            self._synth_generator = ref_generator
            
            if self.verbose:
                print(f"   Best hyperparameters: {self._best_hyperparams}")
        else:
            if self.verbose:
                print(f"\n[2/6] Skipping GAN tuning")
        
        # ============================================================
        # [3] GET ALL MODEL ARCHITECTURES
        # ============================================================
        if self.verbose:
            print(f"\n[3/6] Setting up model architectures...")
        
        u_eval, u_cal = self._get_architecture_universes()
        n_total_models = len(u_eval) + len(u_cal)
        pool_regime = "lofo_eval(linear)"
        linear_model_names = self._get_model_names(method_name)
        architectures_M_train = [
            architecture for architecture in u_cal
            if architecture.family == "linear"
            and (
                method_name == "linear"
                or architecture.name in linear_model_names
                or any(architecture.name.startswith(f"{name}_cal_") for name in linear_model_names)
            )
        ]
        M_calibration = M
        
        if M_calibration == 0:
            raise ValueError("No linear models found for calibration!")
        if M_calibration > len(architectures_M_train):
            raise ValueError(
                f"M={M_calibration} exceeds the {len(architectures_M_train)} eligible "
                "linear architectures in U_cal."
            )
        self._build_model_pools(pool_regime, 1, fold_idx=0)
        
        if self.verbose:
            print(f"   Total: {n_total_models}, H_cal: {M_calibration}, H_eval: {self.pool_config.n_eval}")
        
        # ============================================================
        # [4] SETUP K-FOLD CROSS-VALIDATION
        # ============================================================
        if self.verbose:
            print(f"\n[4/6] Setting up {n_folds}-fold cross-validation...")
        
        if self.task_type == 'classification':
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full, y_full)
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=CV_RANDOM_STATE)
            fold_iterator = kfold.split(X_full)
        
        fold_results = []
        all_uncalibrated_spearmans = []
        all_calibrated_spearmans = []
        
        # ============================================================
        # [5] RUN EXPERIMENT FOR EACH FOLD
        # ============================================================
        if self.verbose:
            print(f"\n[5/6] Running {n_folds}-fold experiment...")
        
        for fold_idx, (train_index, test_index) in enumerate(fold_iterator):
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"FOLD {fold_idx + 1}/{n_folds}")
                print(f"{'='*70}")
            
            # Split data
            X_train_fold = X_full.iloc[train_index].reset_index(drop=True)
            y_train_fold = y_full.iloc[train_index].reset_index(drop=True)
            X_test_fold = X_full.iloc[test_index].reset_index(drop=True)
            y_test_fold = y_full.iloc[test_index].reset_index(drop=True)

            X_train_fold_proc, X_test_proc, y_train_fold_proc, y_test_proc, _ = self.data_loader.prepare_data(
                X_train_fold, X_test_fold, y_train_fold, y_test_fold, task_type=self.task_type
            )

            if self.verbose:
                print(f"   D_train size: {len(X_train_fold_proc)}")
                print(f"   D_test size: {len(X_test_proc)}")
            
            # Split for calibration
            if self.task_type == 'classification':
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx,
                    stratify=y_train_fold_proc
                )
            else:
                X_train_calib, X_test_calib, y_train_calib, y_test_calib = train_test_split(
                    X_train_fold_proc, y_train_fold_proc,
                    test_size=calib_test_ratio,
                    random_state=CV_RANDOM_STATE + fold_idx
                )
            
            architectures_M_test, _, pool_meta = self._build_model_pools(
                pool_regime, 1, fold_idx
            )
            cal_rng = np.random.default_rng(pool_meta["cal_seed"])
            cal_indices = cal_rng.choice(len(architectures_M_train), size=M, replace=False)
            architectures_M_train = [architectures_M_train[index] for index in cal_indices]
            pool_meta["h_cal_ids"] = [a.stable_id for a in architectures_M_train]
            pool_meta["M_calibration"] = len(architectures_M_train)
            pool_meta["excluded_family"] = "linear"

            m_train_names = [a.name for a in architectures_M_train]
            m_test_names = [a.name for a in architectures_M_test]
            
            if self.verbose:
                print(f"   M_train (linear): {m_train_names[:3]}... ({len(m_train_names)} total)")
                print(f"   M_test (non-linear): {m_test_names[:3]}... ({len(m_test_names)} total)")
            
            # Train generative model
            if self.verbose:
                print(f"   Training {self.synth_method}...")
            
            fold_generator = self._train_generative_model_for_fold(
                X_train_fold_proc, y_train_fold_proc,
                use_cached_hyperparams=(self._best_hyperparams is not None)
            )
            
            # Generate synthetic data
            n_synth = int(len(X_test_proc) * synth_size_multiplier)
            X_synth, y_synth = fold_generator.generate(n_samples=n_synth)
            
            if self.task_type == 'classification':
                y_synth = y_synth.astype(int)
            else:
                y_synth = y_synth.astype(float)
            
            # Train M_train models
            trained_m_train_models = []
            for config in architectures_M_train:
                model = self._train_pool_model(config, X_train_calib, y_train_calib, "calibration", fold_idx)
                trained_m_train_models.append(model)
            
            # Fit calibrator
            self.calibrator.fit(
                calibration_models=trained_m_train_models,
                X_synth=X_synth,
                y_synth=y_synth,
                X_real_val=X_test_calib,
                y_real_val=y_test_calib
            )
            
            # Train M_test models
            trained_m_test_models = []
            for config in architectures_M_test:
                model = self._train_pool_model(config, X_train_fold_proc, y_train_fold_proc, "evaluation", fold_idx)
                trained_m_test_models.append(model)
            
            # Compute losses
            fold_real_losses = []
            fold_synth_losses = []
            fold_calib_losses = []
            fold_model_names = []

            fold_per_sample_real = []
            fold_per_sample_synth = []
            fold_per_sample_calib = []
            
            for config, model in zip(architectures_M_test, trained_m_test_models):
                real_eval = self.model_selector.evaluate_model(model, X_test_proc, y_test_proc)
                synth_eval = self.model_selector.evaluate_model(model, X_synth, y_synth)
                calib_loss = self.calibrator.evaluate_calibrated_loss(model, X_synth, y_synth)
                
                fold_real_losses.append(real_eval['loss'])
                fold_synth_losses.append(synth_eval['loss'])
                fold_calib_losses.append(calib_loss)
                fold_model_names.append(config.name)

                per_sample_real = self.calibrator._compute_sample_losses(model, X_test_proc, y_test_proc)
                per_sample_synth = self.calibrator._compute_sample_losses(model, X_synth, y_synth)
                per_sample_calib = per_sample_synth * self.calibrator.weights * n_synth

                fold_per_sample_real.append(per_sample_real)
                fold_per_sample_synth.append(per_sample_synth)
                fold_per_sample_calib.append(per_sample_calib)
            
            fold_real_losses = np.array(fold_real_losses)
            fold_synth_losses = np.array(fold_synth_losses)
            fold_calib_losses = np.array(fold_calib_losses)
            
            # Compute correlations
            uncalib_spearman, uncalib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_synth_losses
            )
            calib_spearman, calib_pvalue = self.ci_estimator.compute_spearman(
                fold_real_losses, fold_calib_losses
            )
            
            all_uncalibrated_spearmans.append(uncalib_spearman)
            all_calibrated_spearmans.append(calib_spearman)

                        # Rank preservation analysis
            rank_analysis_uncalib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_synth_losses
            )
            rank_analysis_calib = self.metrics.compute_rank_preservation_with_guarantees(
                fold_real_losses, fold_calib_losses
            )
            
            # Store fold results
            fold_result = {
                'fold': fold_idx + 1,
                'n_train_calib': len(X_train_calib),
                'n_test_calib': len(X_test_calib),
                'n_test': len(X_test_proc),
                'n_synth': n_synth,
                'm_train_architectures': m_train_names,
                'm_test_architectures': m_test_names,
                'real_losses': fold_real_losses,
                'synth_losses': fold_synth_losses,
                'calibrated_synth_losses': fold_calib_losses,
                'uncalibrated_spearman': uncalib_spearman,
                'uncalibrated_pvalue': uncalib_pvalue,
                'calibrated_spearman': calib_spearman,
                'calibrated_pvalue': calib_pvalue,
                'rank_analysis_uncalibrated': rank_analysis_uncalib,
                'rank_analysis_calibrated': rank_analysis_calib,
                'model_names': fold_model_names,
                'per_sample_real_losses': fold_per_sample_real,
                'per_sample_synth_losses': fold_per_sample_synth,
                'per_sample_calibrated_losses': fold_per_sample_calib,
                'weights': self.calibrator.weights.copy()
            }
            self._attach_pool_metadata(
                fold_result, pool_meta, architectures_M_test, architectures_M_train,
                fold_real_losses, fold_synth_losses, fold_calib_losses,
            )
            fold_results.append(fold_result)
            
            if self.verbose:
                print(f"\n   Uncalibrated ρ: {uncalib_spearman:.3f}")
                print(f"   Calibrated ρ:   {calib_spearman:.3f} ({calib_spearman - uncalib_spearman:+.3f})")
        
        # ============================================================
        # [6] AGGREGATE RESULTS
        # ============================================================
        if self.verbose:
            print(f"\n[6/6] Computing aggregate statistics...")
        
        uncalib_stats = self.ci_estimator.aggregate_ci_from_samples(all_uncalibrated_spearmans)
        calib_stats = self.ci_estimator.aggregate_ci_from_samples(all_calibrated_spearmans)
        
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"AGGREGATE RESULTS ({n_folds} folds)")
            print(f"{'='*80}")
            print(f"Uncalibrated: {uncalib_stats['mean']:.3f} ± {uncalib_stats['std']:.3f}")
            print(f"  95% CI: [{uncalib_stats['ci_lower']:.3f}, {uncalib_stats['ci_upper']:.3f}]")
            print(f"Calibrated:   {calib_stats['mean']:.3f} ± {calib_stats['std']:.3f}")
            print(f"  95% CI: [{calib_stats['ci_lower']:.3f}, {calib_stats['ci_upper']:.3f}]")
        
        # Cache data
        self.xreal = X_test_proc
        self.yreal = y_test_proc
        self.xsynth = X_synth
        self.ysynth = y_synth
        self._synth_data_cached = (X_synth, y_synth)

        if self._synthesizer is None and fold_generator is not None:
            # Store the underlying synthesizer for SDK methods (CTGAN, TVAE, GaussianCopula)
            if hasattr(fold_generator, 'synthesizer') and fold_generator.synthesizer is not None:
                self._synthesizer = fold_generator.synthesizer
            # For TabPFGen, store the generator itself
            elif hasattr(fold_generator, '_tabpfgen') and fold_generator._tabpfgen is not None:
                self._synthesizer = fold_generator
            # For TabDDPM, store the plugin
            elif hasattr(fold_generator, '_tabddpm_plugin') and fold_generator._tabddpm_plugin is not None:
                self._synthesizer = fold_generator
            else:
                # Fallback: store the whole generator
                self._synthesizer = fold_generator
            self._synth_generator = fold_generator
        
        # SHAP analysis
        shap_analyzer = None
        if analyze_shap and self._synth_data_cached is not None:
            calibration_weights = self.calibrator.compute_weights_for_samples(y_synth)
            
            if calibration_weights is not None and len(calibration_weights) > 0:

                y_real_values = y_test_proc.values if hasattr(y_test_proc, 'values') else np.array(y_test_proc)
                
                shap_analyzer = self.analyze_calibration_weights_with_shap(
                    X_synth=X_synth,
                    y_synth=y_synth,
                    calibration_weights=calibration_weights,
                    X_real=X_test_proc,
                    y_real=y_real_values,
                    plot_types=shap_plot_types,
                    max_display=shap_max_display,
                    verbose=self.verbose
                )

        # Store results
        self.results = {
            'dataset': self.dataset_name,
            'synth_method': self.synth_method,
            'task_type': self.task_type,
            'n_folds': n_folds,
            'M_calibration': M_calibration,
            'n_evaluation_models': self.pool_config.n_eval,
            'fold_results': fold_results,
            'iteration_results': fold_results,  # Backward compatibility
            'uncalibrated_stats': uncalib_stats,
            'calibrated_stats': calib_stats,
            'uncalibrated_spearmans': all_uncalibrated_spearmans,
            'calibrated_spearmans': all_calibrated_spearmans,
            'shap_analyzer': shap_analyzer
        }
        
        if self.verbose:
            print(f"\n{'='*80}")
            print("EXPERIMENT COMPLETE!")
            print(f"{'='*80}")
        
        return self.results

    def visualize_correlation_results(self,
                                      figsize: Tuple[int, int] = (16, 12),
                                      topk_list: Optional[List[int]] = None,
                                      topk_focus_k: int = 5,
                                      plot_topk_metrics: bool = True,
                                      calibration_method: Optional[str] = None):
        """
        Visualize correlation results with per-fold scatter plots.
        
        Creates:
        1. Correlation comparison bar chart (uncalibrated vs calibrated)
        2. Top-k ranking metrics bar chart (Spearman@k, NDCG@k, Hit-Rate@k)
        3. Individual scatter plots for each fold (real vs synthetic losses)

        Args:
            figsize: Base figure size used for top-k metrics chart
            topk_list: List of k values to evaluate (default: [1, 3, 5, 10])
            topk_focus_k: Focus k for the top-k bar chart
            plot_topk_metrics: Whether to plot top-k ranking metrics
            calibration_method: Calibration method to visualize. Defaults to the
                first method used by the experiment.
        """
        if not self.results:
            print("No results to visualize. Run run_kfold_calibration_experiment first.")
            return

        calibration_method = self._resolve_calibration_method(calibration_method)
        
        n_iterations = self.results['n_folds'] if 'n_folds' in self.results else self.results.get('n_shuffle_iterations', 0)
        iteration_results = self.results.get('fold_results', self.results.get('iteration_results', []))
        
        # Figure 1: Correlation comparison
        fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))
        
        # Ax 1: Bar chart comparison with error bars
        ax = axes1[0]
        calibrated_label = (
            f'Calibrated ({calibration_method})'
            if calibration_method is not None
            else 'Calibrated'
        )
        methods = ['Uncalibrated', calibrated_label]
        uncalib_stats = self.results['uncalibrated_stats']
        calib_stats = (
            self.results['calibration_methods_stats'][calibration_method]
            if calibration_method is not None
            else self.results['calibrated_stats']
        )
        means = [uncalib_stats['mean'], calib_stats['mean']]
        stds = [uncalib_stats['std'], calib_stats['std']]
        
        bars = ax.bar(methods, means, yerr=stds, 
                     color=['coral', 'lightgreen'], alpha=0.7, 
                     edgecolor='black', linewidth=2, capsize=10)
        ax.set_ylabel('Spearman Correlation', fontsize=12)
        ax.set_title(f'Spearman Correlation Comparison\n(Mean ± Std over {n_iterations} folds)', 
                    fontsize=13, fontweight='bold')
        ax.set_ylim([0, 1.15])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Show mean ± std and 95% CI
        for i, (mean, std) in enumerate(zip(means, stds)):
            ci = [uncalib_stats, calib_stats][i]
            ax.text(i, mean + std + 0.05, f'{mean:.3f}±{std:.3f}\nCI:[{ci["ci_lower"]:.3f},{ci["ci_upper"]:.3f}]',
                   ha='center', fontsize=8, fontweight='bold')
        
        # Ax 2: Distribution of Spearman values across folds
        ax = axes1[1]
        positions = [1, 2]
        data = [
            self.results['uncalibrated_spearmans'],
            (
                self.results['calibration_methods_spearmans'][calibration_method]
                if calibration_method is not None
                else self.results['calibrated_spearmans']
            )
        ]
        
        bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True)
        bp['boxes'][0].set_facecolor('coral')
        bp['boxes'][1].set_facecolor('lightgreen')
        for box in bp['boxes']:
            box.set_alpha(0.7)
        
        ax.set_xticks(positions)
        ax.set_xticklabels(['Uncalibrated', calibrated_label])
        ax.set_ylabel('Spearman Correlation', fontsize=12)
        ax.set_title(f'Distribution of Spearman Correlation\nacross {n_iterations} folds', 
                    fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        method_suffix = f'_{calibration_method}' if calibration_method is not None else ''
        self._save_figure(fig1, f'correlation_comparison{method_suffix}')
        plt.show()

        topk_metrics = self.compute_topk_metrics(
            topk_list=topk_list,
            topk_focus_k=topk_focus_k,
            calibration_method=calibration_method,
        )
        if plot_topk_metrics and topk_metrics is not None:
            focus_k = topk_metrics['focus_k']
            metrics_order = ['spearman', 'ndcg', 'hit_rate']
            metric_labels = [
                f'Spearman@{focus_k}',
                f'NDCG@{focus_k}',
                f'Hit-Rate@{focus_k}'
            ]

            uncalib_means = []
            uncalib_stds = []
            calib_means = []
            calib_stds = []
            for metric in metrics_order:
                summary = topk_metrics['summary'][(focus_k, metric)]
                uncalib_means.append(summary['uncalibrated_mean'])
                uncalib_stds.append(summary['uncalibrated_std'])
                calib_means.append(summary['calibrated_mean'])
                calib_stds.append(summary['calibrated_std'])

            all_means = np.asarray(uncalib_means + calib_means, dtype=float)
            if not np.all(np.isnan(all_means)):
                fig3, ax3 = plt.subplots(figsize=(figsize[0] * 0.6, figsize[1] * 0.4))
                x = np.arange(len(metric_labels))
                width = 0.35

                ax3.bar(x - width / 2, uncalib_means, width, yerr=uncalib_stds,
                        color='coral', alpha=0.7, edgecolor='black',
                        linewidth=1.5, capsize=6, label='Uncalibrated')
                ax3.bar(x + width / 2, calib_means, width, yerr=calib_stds,
                        color='lightgreen', alpha=0.7, edgecolor='black',
                        linewidth=1.5, capsize=6, label=calibrated_label)

                ax3.set_xticks(x)
                ax3.set_xticklabels(metric_labels)
                ax3.set_ylabel('Score', fontsize=12)
                ax3.set_title(
                    f'Top-k Ranking Metrics (k={focus_k})\nTop-k based on real losses',
                    fontsize=13, fontweight='bold'
                )
                ax3.axhline(0, color='black', linewidth=0.8, alpha=0.6)
                ax3.grid(True, alpha=0.3, axis='y')
                ax3.legend()
                plt.tight_layout()
                self._save_figure(fig3, f'topk_metrics_k{focus_k}{method_suffix}')
                plt.show()
        
        # Figure 2: Per-fold scatter plots
        n_cols = min(5, n_iterations)
        n_rows = (n_iterations + n_cols - 1) // n_cols
        
        fig2, axes2 = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows), constrained_layout=False)
        if n_iterations == 1:
            axes2 = np.array([[axes2]])
        elif n_rows == 1:
            axes2 = axes2.reshape(1, -1)
        
        for iter_idx, iter_result in enumerate(iteration_results):
            row = iter_idx // n_cols
            col = iter_idx % n_cols
            ax = axes2[row, col]
            
            real_losses = iter_result['real_losses']
            synth_losses = iter_result['synth_losses']
            if calibration_method is None:
                method_result = iter_result
            else:
                method_result = iter_result['calibration_methods'][calibration_method]
            calibrated_losses = method_result['calibrated_synth_losses']
            
            # Plot uncalibrated
            ax.scatter(real_losses, synth_losses, 
                      s=60, alpha=0.6, edgecolors='black', 
                      label=f"Uncalib (ρ={iter_result['uncalibrated_spearman']:.2f})",
                      marker='o', c='coral')
            
            # Plot calibrated
            ax.scatter(real_losses, calibrated_losses,
                      s=60, alpha=0.6, edgecolors='black',
                      label=f"Calib {calibration_method} (ρ={method_result['calibrated_spearman']:.2f})"
                      if calibration_method is not None
                      else f"Calib (ρ={method_result['calibrated_spearman']:.2f})",
                      marker='^', c='lightgreen')
            
            # Perfect correlation line
            all_vals = np.concatenate([real_losses, synth_losses, calibrated_losses])
            min_val, max_val = all_vals.min(), all_vals.max()
            margin = (max_val - min_val) * 0.1
            ax.plot([min_val - margin, max_val + margin], 
                   [min_val - margin, max_val + margin], 
                   'k--', alpha=0.5, linewidth=1, label='Perfect')
            
            ax.set_xlabel('Real Losses', fontsize=8)
            ax.set_ylabel('Synthetic Losses', fontsize=8)
            fold_num = iter_result.get('fold', iter_idx + 1)
            ax.set_title(f'Fold {fold_num}', fontsize=11, fontweight='bold')
            ax.legend(fontsize=8, loc='upper left')
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(n_iterations, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes2[row, col].axis('off')
        
        plt.subplots_adjust(
            left=0.06, right=0.98,
            bottom=0.06, top=0.90,
            wspace=0.25,
            hspace=0.35
        )
        
        scatter_title = 'Real Losses vs Synthetic Losses (per fold)'
        if calibration_method is not None:
            scatter_title += f' | {calibration_method}'
        plt.suptitle(scatter_title,
                    fontsize=14, fontweight='bold', y=1.02)
        self._save_figure(fig2, f'per_fold_scatter{method_suffix}')
        plt.show()

        return topk_metrics

    def compute_topk_metrics(self,
                             topk_list: Optional[List[int]] = None,
                             topk_focus_k: int = 5,
                             calibration_method: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Compute top-k ranking metrics without plotting.

        Args:
            topk_list: List of k values to evaluate.
            topk_focus_k: Preferred k returned for plotting.
            calibration_method: Calibration method to evaluate. Defaults to the
                first method used by the experiment.

        Returns a dictionary with per-fold metrics, aggregated summary, and focus k.
        """
        if not self.results:
            print("No results to compute. Run run_kfold_calibration_experiment first.")
            return None

        calibration_method = self._resolve_calibration_method(calibration_method)
        iteration_results = self.results.get('fold_results', self.results.get('iteration_results', []))
        if topk_list is None:
            topk_list = [1, 3, 5, 10]
        if topk_focus_k not in topk_list:
            topk_list = sorted(set(topk_list + [topk_focus_k]))

        topk_summary = {}
        for k in topk_list:
            topk_summary[k] = {
                'uncalib': {'spearman': [], 'ndcg': [], 'hit_rate': []},
                'calib': {'spearman': [], 'ndcg': [], 'hit_rate': []}
            }

        min_models = None
        for iter_result in iteration_results:
            real_losses = np.asarray(iter_result['real_losses'], dtype=float)
            synth_losses = np.asarray(iter_result['synth_losses'], dtype=float)
            if calibration_method is None:
                calibrated_losses = np.asarray(iter_result['calibrated_synth_losses'], dtype=float)
            else:
                calibrated_losses = np.asarray(
                    iter_result['calibration_methods'][calibration_method]['calibrated_synth_losses'],
                    dtype=float,
                )

            n_models = len(real_losses)
            if min_models is None or n_models < min_models:
                min_models = n_models

            for k in topk_list:
                uncalib_metrics = self.metrics.topk_metrics(real_losses, synth_losses, k)
                calib_metrics = self.metrics.topk_metrics(real_losses, calibrated_losses, k)

                topk_summary[k]['uncalib']['spearman'].append(uncalib_metrics['spearman'])
                topk_summary[k]['uncalib']['ndcg'].append(uncalib_metrics['ndcg'])
                topk_summary[k]['uncalib']['hit_rate'].append(uncalib_metrics['hit_rate'])

                topk_summary[k]['calib']['spearman'].append(calib_metrics['spearman'])
                topk_summary[k]['calib']['ndcg'].append(calib_metrics['ndcg'])
                topk_summary[k]['calib']['hit_rate'].append(calib_metrics['hit_rate'])

        if min_models is None or min_models == 0:
            print("No per-fold losses available for top-k metrics.")
            return None

        def _aggregate(values: List[float]) -> Tuple[float, float]:
            vals = np.asarray(values, dtype=float)
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                return np.nan, np.nan
            std = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
            return float(np.mean(vals)), float(std)

        summary = {}
        for k in topk_list:
            for metric in ['spearman', 'ndcg', 'hit_rate']:
                mean_u, std_u = _aggregate(topk_summary[k]['uncalib'][metric])
                mean_c, std_c = _aggregate(topk_summary[k]['calib'][metric])
                summary[(k, metric)] = {
                    'uncalibrated_mean': mean_u,
                    'uncalibrated_std': std_u,
                    'calibrated_mean': mean_c,
                    'calibrated_std': std_c,
                    'n_folds': len(topk_summary[k]['uncalib'][metric])
                }

        focus_k = min(topk_focus_k, min_models)
        if focus_k not in topk_summary:
            focus_k = topk_list[0]

        result = {
            'k_list': topk_list,
            'per_fold': topk_summary,
            'summary': summary,
            'focus_k': focus_k,
            'calibration_method': calibration_method,
        }
        self.results['topk_metrics'] = result
        return result

    def _resolve_calibration_method(self, calibration_method: Optional[str]) -> Optional[str]:
        methods = self.results.get('calibration_methods_used')
        if methods is None:
            methods = list(self.results.get('calibration_methods_stats', {}))

        if not methods:
            if calibration_method is not None:
                raise ValueError(
                    f"Calibration method {calibration_method!r} is unavailable because "
                    "this experiment contains no per-method results."
                )
            return None

        selected_method = calibration_method if calibration_method is not None else methods[0]
        if selected_method not in methods:
            raise ValueError(
                f"Unknown calibration method {calibration_method!r}. "
                f"Available methods: {', '.join(methods)}"
            )

        iteration_results = self.results.get(
            'fold_results', self.results.get('iteration_results', [])
        )
        missing_folds = [
            iter_result.get('fold', index + 1)
            for index, iter_result in enumerate(iteration_results)
            if selected_method not in iter_result.get('calibration_methods', {})
        ]
        if missing_folds:
            raise ValueError(
                f"Calibration method {selected_method!r} has no results for "
                f"fold(s) {missing_folds}."
            )
        return selected_method

    def compare_vectors(self,
                        iteration: int = 1,
                        model_idx: int = 0,
                        top_n: int = 10):
        """
        Compare real vs synthetic sample losses for a specific model.
        
        For each real sample, finds the nearest synthetic sample (by feature distance)
        and compares their losses. Useful for understanding how calibration affects
        the relationship between real and synthetic samples.
        
        Args:
            iteration: Fold number (1-indexed)
            model_idx: Index of the evaluation model to analyze
            top_n: Number of comparisons to print (sorted by distance)
        """
        if not self.results:
            print("No results to visualize. Run run_kfold_calibration_experiment first.")
            return
        
        iteration_results = self.results.get('fold_results', self.results.get('iteration_results', []))
        n_iterations = len(iteration_results)
        
        if iteration < 1 or iteration > n_iterations:
            print(f"Invalid iteration {iteration}. Must be between 1 and {n_iterations}.")
            return
        
        iter_result = iteration_results[iteration - 1]
        
        # Check if per-sample data exists
        if 'per_sample_real_losses' not in iter_result:
            print("Per-sample losses not available. Re-run experiment with updated code.")
            return
        
        model_names = iter_result['model_names']
        if model_idx >= len(model_names):
            print(f"Invalid model_idx {model_idx}. Must be < {len(model_names)}.")
            return
        
        # Get per-sample losses for the specified model
        real_losses = iter_result['per_sample_real_losses'][model_idx]
        synth_losses = iter_result['per_sample_synth_losses'][model_idx]
        calibrated_losses = iter_result['per_sample_calibrated_losses'][model_idx]
        
        # Get weights from calibrator
        weights = iter_result['weights']

        if weights is None:
            print("Sample weights are not available for this experiment.")
            return
        
        # Get cached data
        if self._synth_data_cached is None:
            print("Synthetic data not cached. Cannot compare feature distances.")
            return
        
        X_synth_df, y_synth = self._synth_data_cached
        
        print(f"\n{'='*100}")
        print(f"SAMPLE COMPARISON: {model_names[model_idx]} (Fold {iteration})")
        print(f"{'='*100}")
        print(f"Real test samples: {len(real_losses)}")
        print(f"Synthetic samples: {len(synth_losses)}")
        print(f"Calibrated samples with non-zero weight: {np.sum(weights > 1e-8) if weights is not None else 'N/A'}")
        
        # Nearest-neighbor comparison: find closest synthetic sample for each real sample
        if self.xreal is not None and self._synth_data_cached is not None:
            X_real = self.xreal
            
            # Select only numeric columns for distance calculation
            numeric_cols = X_real.select_dtypes(include=[np.number]).columns.tolist()
            
            if len(numeric_cols) == 0:
                print("\nNo numeric columns available for distance calculation.")
            else:
                X_real_numeric = X_real[numeric_cols].values.astype(float)
                X_synth_numeric = X_synth_df[numeric_cols].values.astype(float)
                
                # Normalize features (z-score) for fair distance comparison
                real_mean = np.mean(X_real_numeric, axis=0)
                real_std = np.std(X_real_numeric, axis=0) + 1e-8
                X_real_norm = X_real_numeric - real_mean
                X_synth_norm = X_synth_numeric
                
                print(f"\n{'='*100}")
                print(f"NEAREST NEIGHBOR COMPARISON (using {len(numeric_cols)} numeric features)")
                print(f"{'='*100}")
                print(f"{'Real Idx':<10} {'Nearest Synth':<15} {'Distance':<12} {'Real Loss':<12} {'Synth Loss':<12} {'Calib Loss':<12} {'Loss Diff':<12} {'Weight':<12}")
                print("-"*100)
                
                # For each real sample, find nearest synthetic sample
                comparisons = []
                for r_idx in range(len(X_real_norm)):
                    real_sample = X_real_norm[r_idx]
                    # Compute distances to all synthetic samples
                    dists = np.linalg.norm(X_synth_norm - real_sample, axis=1)
                    nearest_idx = np.argmin(dists)
                    min_dist = dists[nearest_idx]
                    
                    r_loss = real_losses[r_idx] if r_idx < len(real_losses) else np.nan
                    s_loss = synth_losses[nearest_idx]
                    c_loss = s_loss * weights[nearest_idx]
                    weight = weights[nearest_idx]
                    loss_diff = s_loss - r_loss
                    
                    comparisons.append((r_idx, nearest_idx, min_dist, r_loss, s_loss, c_loss, loss_diff, weight))
                
                # Sort by distance and print top_n closest pairs
                comparisons.sort(key=lambda x: x[2])
                for comp in comparisons[:top_n]:
                    r_idx, s_idx, dist, r_loss, s_loss, c_loss, loss_diff, weight = comp
                    print(f"{r_idx:<10} {s_idx:<15} {dist:<12.4f} {r_loss:<12.4f} {s_loss:<12.4f} {c_loss:<12.4f} {loss_diff:<+12.4f} {weight:<12.6f}")

    def visualize_loss_distributions(self, iteration: int = None, bins: int = 15, 
                                     figsize: Tuple[int, int] = None):
        """Visualize distributions of losses across evaluation models."""
        if not self.results:
            print("No results. Run experiment first.")
            return
        
        fold_results = self.results['fold_results']
        
        if iteration is not None:
            if iteration < 1 or iteration > len(fold_results):
                print(f"Invalid iteration {iteration}.")
                return
            iterations_to_show = [fold_results[iteration - 1]]
        else:
            iterations_to_show = fold_results
        
        n_show = len(iterations_to_show)
        if figsize is None:
            figsize = (15, 4 * n_show)
        
        fig, axes = plt.subplots(n_show, 3, figsize=figsize)
        if n_show == 1:
            axes = axes.reshape(1, -1)
        
        for row_idx, fold_result in enumerate(iterations_to_show):
            real = fold_result['real_losses']
            synth = fold_result['synth_losses']
            calib = fold_result['calibrated_synth_losses']
            
            all_losses = np.concatenate([real, synth, calib])
            x_range = (all_losses.min() - 0.1*(all_losses.max()-all_losses.min()),
                       all_losses.max() + 0.1*(all_losses.max()-all_losses.min()))
            
            for col, (data, color, title) in enumerate([
                (real, 'steelblue', 'Real'),
                (synth, 'coral', 'Uncalibrated'),
                (calib, 'lightgreen', 'Calibrated')
            ]):
                ax = axes[row_idx, col]
                ax.hist(data, bins=bins, color=color, edgecolor='black', alpha=0.7, range=x_range)
                ax.axvline(np.mean(data), color='red', linestyle='--', linewidth=2)
                ax.set_title(f'Fold {fold_result["fold"]}: {title}')
                ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Loss Distributions', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_figure(fig, 'loss_distributions')
        plt.show()

    def analyze_calibration_weights_with_shap(self,
                                             X_synth: pd.DataFrame,
                                             y_synth: pd.Series,
                                             calibration_weights: np.ndarray,
                                             X_real: pd.DataFrame,
                                             y_real: np.ndarray,
                                             plot_types: List[str] = ["dot"],
                                             max_display: int = 15,
                                             verbose: bool = True) -> Optional[SHAPWeightsAnalyzer]:
        """
        Perform dual SHAP analysis for calibration interpretability.
        """
        if verbose:
            print(f"\n{'='*80}")
            print("ANALYZING WITH SHAP (Dual Analysis)")
            print(f"{'='*80}")
        
        # Create analyzer with both weight and y_real data
        analyzer = SHAPWeightsAnalyzer(
            X_synth=X_synth,
            y_synth=y_synth, 
            calibration_weights=calibration_weights,
            X_real=X_real,
            y_real=y_real
        )
        analyzer.fit_surrogate_model(verbose=verbose)
        analyzer.explain(verbose=verbose)
        
        # Print summary for weights
        analyzer.summary_report(target="weights")
        
        # Print summary for y_real if available
        if X_real is not None and y_real is not None:
            analyzer.summary_report(target="y_real")
        
        # Plot summaries for weights
        for plot_type in plot_types:
            if plot_type in ["dot", "bar", "violin"]:
                fig = analyzer.plot_summary(
                    plot_type=plot_type,
                    max_display=max_display,
                    show=False,
                    target="weights"
                )
                self._save_figure(fig, f"shap_weights_{plot_type}")
                plt.show()
        
        # Plot summaries for y_real if available
        if X_real is not None and y_real is not None:
            for plot_type in plot_types:
                if plot_type in ["dot", "bar", "violin"]:
                    fig = analyzer.plot_summary(
                        plot_type=plot_type,
                        max_display=max_display,
                        show=False,
                        target="y_real"
                    )
                    self._save_figure(fig, f"shap_y_real_{plot_type}")
                    plt.show() 
        
        return analyzer
    
    def visualize_per_model_sample_losses(self,
                                           iteration: int = 1,
                                           models_per_row: int = 4,
                                           bins: int = 30,
                                           figsize_per_model: Tuple[float, float] = (4, 3)):
        """
        Visualize per-sample loss distributions for each evaluation model.
        
        For each model, shows histogram of:
        - Real test losses (loss for each sample in test set)
        - Uncalibrated synthetic losses (loss for each sample in synthetic set)
        - Calibrated synthetic losses (weighted loss for each sample)
        
        Args:
            iteration: Fold number to visualize (1-indexed)
            models_per_row: Number of model plots per row
            bins: Number of histogram bins
            figsize_per_model: Figure size for each model subplot
        """
        if not self.results:
            print("No results to visualize. Run run_kfold_calibration_experiment first.")
            return
        
        iteration_results = self.results.get('fold_results', self.results.get('iteration_results', []))
        n_iterations = len(iteration_results)
        
        if iteration < 1 or iteration > n_iterations:
            print(f"Invalid iteration {iteration}. Must be between 1 and {n_iterations}.")
            return
        
        iter_result = iteration_results[iteration - 1]
        
        # Check if per-sample data exists
        if 'per_sample_real_losses' not in iter_result:
            print("Per-sample losses not available. Re-run experiment with updated code.")
            return
        
        model_names = iter_result['model_names']
        per_sample_real = iter_result['per_sample_real_losses']
        per_sample_synth = iter_result['per_sample_synth_losses']
        calibrated_losses = iter_result['per_sample_calibrated_losses'] * len(per_sample_synth)

        n_models = len(model_names)
        n_cols = min(models_per_row, n_models)
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig_width = figsize_per_model[0] * n_cols
        fig_height = figsize_per_model[1] * n_rows
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
        if n_models == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, model_name in enumerate(model_names):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            real_losses = per_sample_real[idx]
            synth_losses = per_sample_synth[idx]
            calib_loss = calibrated_losses[idx]
            
            # Determine x-range from all data
            all_losses = np.concatenate([real_losses, synth_losses])
            
            x_min, x_max = np.percentile(all_losses, [1, 99])
            margin = (x_max - x_min) * 0.1
            x_range = (max(0, x_min - margin), x_max + margin)
            
            # Plot overlaid histograms
            ax.hist(real_losses, bins=bins, color='steelblue', alpha=0.5, 
                   range=x_range, density=True, label=f'Real (μ={np.mean(real_losses):.3f})')
            ax.hist(synth_losses, bins=bins, color='coral', alpha=0.5,
                   range=x_range, density=True, label=f'Synth (μ={np.mean(synth_losses):.3f})')
            ax.hist(calib_loss, bins=bins, color='lightgreen', alpha=0.5,
                   range=x_range, density=True, label=f'Calib (μ={np.mean(calib_loss):.3f})')
                

            ax.axvline(np.mean(real_losses), color='steelblue', linestyle=':')
            ax.axvline(np.mean(synth_losses), color='coral', linestyle=':')
            ax.axvline(np.mean(calib_loss), color='lightgreen', linestyle=':')
            
            ax.set_xlabel('Loss', fontsize=8)
            ax.set_ylabel('Density', fontsize=8)
            ax.set_title(f'{model_name[:20]}', fontsize=9, fontweight='bold')
            ax.legend(fontsize=6, loc='upper right')
            ax.tick_params(axis='both', labelsize=7)
            ax.grid(True, alpha=0.3, axis='y')
        
        # Hide empty subplots
        for idx in range(n_models, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        fold_num = iter_result.get('fold', iteration)
        plt.suptitle(f'Per-Sample Loss Distributions by Model (Fold {fold_num}, {n_models} models)\n'
                    f'Real: {len(per_sample_real[0])} test samples | Synth: {len(per_sample_synth[0])} synthetic samples',
                    fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()

        self._save_figure(fig, 'per_model_sample_losses')
        plt.show()
        
        # Print summary statistics table
        print("\n" + "="*110)
        print(f"PER-SAMPLE LOSS STATISTICS BY MODEL (Fold {fold_num})")
        print("="*110)
        print(f"{'Model':<25} {'Real μ':<10} {'Real σ':<10} {'Synth μ':<10} {'Synth σ':<10} {'Bias':<10}")
        print("-"*110)
        
        for idx, model_name in enumerate(model_names):
            real_mean = np.mean(per_sample_real[idx])
            real_std = np.std(per_sample_real[idx])
            synth_mean = np.mean(per_sample_synth[idx])
            synth_std = np.std(per_sample_synth[idx])
            
            bias = synth_mean - real_mean
            
            print(f"{model_name[:24]:<25} {real_mean:<10.4f} {real_std:<10.4f} {synth_mean:<10.4f} {synth_std:<10.4f} {bias:<+10.4f}")
        
        print("="*110)
    
    def print_summary_table(self):
        """Print summary of correlation estimation results."""
        if not self.results:
            print("No results to print. Run run_kfold_calibration_experiment first.")
            return
        
        print("\n" + "="*80)
        print("SUMMARY OF K-FOLD CALIBRATION EXPERIMENT RESULTS")
        print("="*80)
        
        n_folds = self.results.get('n_folds', self.results.get('n_shuffle_iterations', 0))
        uncalib_stats = self.results['uncalibrated_stats']
        calib_stats = self.results['calibrated_stats']
        
        summary_data = {
            'Metric': [
                f'Uncalibrated Spearman (mean over {n_folds} folds)',
                'Uncalibrated Spearman (std)',
                'Uncalibrated 95% CI (t-distribution)',
                'Uncalibrated Standard Error',
                f'Calibrated Spearman (mean over {n_folds} folds)',
                'Calibrated Spearman (std)',
                'Calibrated 95% CI (t-distribution)',
                'Calibrated Standard Error',
                'Spearman Improvement (mean)',
                'Min Uncalibrated Spearman',
                'Max Uncalibrated Spearman',
                'Min Calibrated Spearman',
                'Max Calibrated Spearman'
            ],
            'Value': [
                f"{uncalib_stats['mean']:.3f}",
                f"{uncalib_stats['std']:.3f}",
                f"[{uncalib_stats['ci_lower']:.3f}, {uncalib_stats['ci_upper']:.3f}]",
                f"{uncalib_stats['se']:.4f}",
                f"{calib_stats['mean']:.3f}",
                f"{calib_stats['std']:.3f}",
                f"[{calib_stats['ci_lower']:.3f}, {calib_stats['ci_upper']:.3f}]",
                f"{calib_stats['se']:.4f}",
                f"{calib_stats['mean'] - uncalib_stats['mean']:.3f}",
                f"{min(self.results['uncalibrated_spearmans']):.3f}",
                f"{max(self.results['uncalibrated_spearmans']):.3f}",
                f"{min(self.results['calibrated_spearmans']):.3f}",
                f"{max(self.results['calibrated_spearmans']):.3f}"
            ]
        }
        
        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))
        
        print("\n" + "="*80)
        print("PER-FOLD RESULTS")
        print("="*80)
        
        fold_data = []
        fold_results = self.results.get('fold_results', self.results.get('iteration_results', []))
        for fold_result in fold_results:
            fold_num = fold_result.get('fold', fold_result.get('iteration', 0))
            fold_data.append({
                'Fold': fold_num,
                'Uncalib ρ': f"{fold_result['uncalibrated_spearman']:.3f}",
                'Uncalib p': f"{fold_result['uncalibrated_pvalue']:.4f}",
                'Calib ρ': f"{fold_result['calibrated_spearman']:.3f}",
                'Calib p': f"{fold_result['calibrated_pvalue']:.4f}",
                'Improvement': f"{fold_result['calibrated_spearman'] - fold_result['uncalibrated_spearman']:.3f}"
            })
        
        fold_df = pd.DataFrame(fold_data)
        print(fold_df.to_string(index=False))
        print()
    
    def plot_weight_histograms(self, figsize=(15, 5), bins=50):
        """
        Plot weight distribution and diagnostics for sample-level calibration.
        
        Args:
            runner: ExperimentRunner with fitted calibrator
            figsize: Figure size
            bins: Number of histogram bins
        
        Note: If runner.save_figures is True, figures will be saved to runner.figures_dir
        """
        if not self.calibrator.fitted:
            print("Calibrator is not fitted yet. Run experiment first.")
            return

        if self.calibrator.cl_type == 'per_class':
            if self._synth_data_cached is None:
                print("Cached synthetic data not available for per-class weights.")
                return
            _, y_synth = self._synth_data_cached
            weights = self.calibrator.compute_weights_for_samples(y_synth)
        else:
            weights = self.calibrator.weights
        
        if weights is None or len(weights) == 0:
            print("No weights found.")
            return

        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # 1. Full weight distribution
        ax = axes[0]
        ax.hist(weights, bins=bins, color='steelblue', edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(weights), color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {np.mean(weights):.5f}')
        ax.axvline(1/len(weights), color='orange', linestyle=':', linewidth=2, 
                label=f'Uniform: {1/len(weights):.5f}')
        ax.set_title(f'Sample Weight Distribution\n(n={len(weights)})', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Weight', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=9)
        
        # 2. Non-zero weights only (log scale)
        ax = axes[1]
        nonzero_weights = weights[weights > 1e-8]
        ax.hist(nonzero_weights, bins=min(bins, len(nonzero_weights)), 
                color='coral', edgecolor='black', alpha=0.7)
        ax.set_title(f'Non-zero Weights\n(n={len(nonzero_weights)}/{len(weights)})', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Weight', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 3. Cumulative weight distribution
        ax = axes[2]
        sorted_weights = np.sort(weights)[::-1]  # Descending
        cumsum = np.cumsum(sorted_weights)
        ax.plot(np.arange(len(cumsum)), cumsum, linewidth=2, color='green')
        ax.axhline(0.5, color='red', linestyle='--', alpha=0.7, label='50% cumulative')
        ax.axhline(0.9, color='orange', linestyle='--', alpha=0.7, label='90% cumulative')
        
        # Find where 50% and 90% is reached
        idx_50 = np.searchsorted(cumsum, 0.5)
        idx_90 = np.searchsorted(cumsum, 0.9)
        ax.axvline(idx_50, color='red', linestyle=':', alpha=0.5)
        ax.axvline(idx_90, color='orange', linestyle=':', alpha=0.5)
        
        ax.set_title(f'Cumulative Weight\n(50% at {idx_50}, 90% at {idx_90} samples)', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Sample Rank (desc by weight)', fontsize=11)
        ax.set_ylabel('Cumulative Weight', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        
        plt.tight_layout()
        plt.suptitle('Sample-Level Calibration Weights', fontsize=14, fontweight='bold', y=1.02)
        self._save_figure(fig, 'weight_histograms')
        plt.show()
        
        # Summary statistics
        print("\n" + "="*70)
        print("WEIGHT STATISTICS (Sample-Level Calibration)")
        print("="*70)
        print(f"  Total samples:      {len(weights)}")
        print(f"  Non-zero weights:   {np.sum(weights > 1e-8)}")
        print(f"  Sum of weights:     {np.sum(weights):.6f}")
        print(f"  Mean weight:        {np.mean(weights):.6f}")
        print(f"  Std weight:         {np.std(weights):.6f}")
        print(f"  Min weight:         {np.min(weights):.6f}")
        print(f"  Max weight:         {np.max(weights):.6f}")
        print(f"  Median weight:      {np.median(weights):.6f}")
        print(f"  Effective samples:  {1 / np.sum(weights**2):.1f} (1/sum(w²))")
        print(f"  Gini coefficient:   {(np.sum(np.abs(weights[:, None] - weights[None, :]))) / (2 * len(weights) * np.sum(weights)):.4f}")
        print("="*70)
