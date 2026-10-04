"""KMM-alignment calibration of synthetic samples.

One weight vector ``w`` on the simplex is shared by every term. With ``n``
synthetic objects ``(x_i, y_i)``, ``u = 1/n``, ``L`` (``n x M``) the losses of
the ``M`` calibration models on the synthetic data and ``r`` (``M``) their
losses on the inner real calibration holdout (never the external test set):

* variant ``"sum"``  (``kmm_alignment_sum``):
  ``min a_X (w'K_X w - 2 k_X'w) + a_Y (w'K_Y w - 2 k_Y'w)
  + rho ||r - L'w||^2 + lam ||w - u||^2``
* variant ``"joint"`` (``kmm_alignment_joint``):
  ``min a_Z (w'K_Z w - 2 k_Z'w) + rho ||r - L'w||^2 + lam ||w - u||^2``
  with a product (``K_X * K_Y``) or concat joint kernel.

``(k)_i`` is the mean kernel between synthetic object ``i`` and the real
holdout, computed in blocks. The dense path (``n`` up to ~2000) solves the
problem with cvxpy/CLARABEL.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, fields, replace
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import cvxpy as cp
import numpy as np
import pandas as pd

from .calibrator import SyntheticDataCalibrator
from .kernel_registry import KernelSpec, make_kernel, resolve_bandwidth

logger = logging.getLogger(__name__)

VARIANTS = ("sum", "joint")
SOLVER = "CLARABEL"
_ALIGN_SCALES = ("none", "free_gamma")
_JOINT_KERNELS = ("product", "concat")


@dataclass(frozen=True)
class KMMAlignmentConfig:
    """Hyperparameters; defaults are untuned placeholders (never tuned on external test)."""

    alpha_x: float = 1.0
    alpha_y: float = 1.0
    alpha_z: float = 1.0
    rho: float = 1.0
    lam_uniform: float = 0.1
    kernel_x: KernelSpec = "rbf"
    kernel_y: Optional[KernelSpec] = None  # None: rbf (regression) / delta (classification)
    joint_kernel: str = "product"
    bandwidth_x: Union[str, float] = "reference_kmm"
    bandwidth_y: Union[str, float] = "median_heuristic"
    y_scale: float = 1.0
    align_scale: str = "none"
    normalize_terms: bool = False
    bandwidth_subsample: int = 2000
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("alpha_x", "alpha_y", "alpha_z", "rho", "lam_uniform"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative.")
        if self.y_scale <= 0:
            raise ValueError("y_scale must be positive.")
        if self.align_scale not in _ALIGN_SCALES:
            raise ValueError(f"align_scale must be one of {_ALIGN_SCALES}.")
        if self.joint_kernel not in _JOINT_KERNELS:
            raise ValueError(f"joint_kernel must be one of {_JOINT_KERNELS}.")
        if self.bandwidth_subsample < 2:
            raise ValueError("bandwidth_subsample must be at least 2.")

    @classmethod
    def from_mapping(cls, values: Optional[Mapping[str, Any]]) -> "KMMAlignmentConfig":
        values = dict(values or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown KMM-alignment hyperparameters: {sorted(unknown)}.")
        return cls(**values)


def centering_matrix(n_models: int) -> np.ndarray:
    """``I - 11'/M``, the same centring matrix as the BPR alignment term."""
    return np.eye(n_models) - np.ones((n_models, n_models)) / n_models


@dataclass
class PreparedData:
    xs: np.ndarray
    xr: np.ndarray
    ys: np.ndarray  # (n, 1): standardized float (regression) or integer codes (classification)
    yr: np.ndarray
    n_classes: Optional[int]


def prepare_data(X_synth, y_synth, X_real, y_real, task_type: str) -> PreparedData:
    """Standardize features (and regression targets) on the stacked real+synthetic data."""
    xs = np.asarray(X_synth, dtype=float)
    xr = np.asarray(X_real, dtype=float)
    if len(xs) == 0 or len(xr) == 0:
        raise ValueError("Both real and synthetic datasets must be non-empty.")
    if xs.shape[1] != xr.shape[1]:
        raise ValueError("Real and synthetic feature dimensions do not match.")
    stacked = np.vstack([xr, xs])
    mean, scale = stacked.mean(axis=0), stacked.std(axis=0)
    scale[scale == 0] = 1.0
    xs, xr = (xs - mean) / scale, (xr - mean) / scale

    ys = np.asarray(y_synth).reshape(-1)
    yr = np.asarray(y_real).reshape(-1)
    if len(ys) != len(xs) or len(yr) != len(xr):
        raise ValueError("Feature and target lengths do not match.")
    if task_type == "regression":
        ys, yr = ys.astype(float), yr.astype(float)
        both = np.concatenate([yr, ys])
        y_mean, y_scale = both.mean(), both.std() or 1.0
        return PreparedData(xs, xr, ((ys - y_mean) / y_scale)[:, None], ((yr - y_mean) / y_scale)[:, None], None)
    classes = np.unique(np.concatenate([yr, ys]))
    return PreparedData(
        xs, xr,
        np.searchsorted(classes, ys)[:, None], np.searchsorted(classes, yr)[:, None],
        len(classes),
    )


@dataclass
class KernelTerms:
    """Kernel blocks ``name -> (K, kappa)`` ("x"/"y" for sum, "z" for joint) plus metadata."""

    variant: str
    blocks: Dict[str, Tuple[np.ndarray, np.ndarray]]
    info: Dict[str, Any]


def _y_features(codes: np.ndarray, n_classes: Optional[int], y_scale: float) -> np.ndarray:
    if n_classes is None:
        return y_scale * codes
    return y_scale * np.eye(n_classes)[codes[:, 0]]


def _product_mean_cross(kx, ky, xs, ys, xr, yr, block_size: int = 512) -> np.ndarray:
    total = np.zeros(len(xs))
    for start in range(0, len(xr), block_size):
        stop = start + block_size
        total += (kx(xs, xr[start:stop]) * ky(ys, yr[start:stop])).sum(axis=1)
    return total / len(xr)


def build_kernel_terms(
    config: KMMAlignmentConfig, variant: str, data: PreparedData, task_type: str
) -> KernelTerms:
    """Build the Gram matrices and cross-means; nothing of shape ``n x n_real`` is stored."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got '{variant}'.")
    sub, seed = config.bandwidth_subsample, config.seed
    classification = task_type != "regression"
    y_spec = config.kernel_y if config.kernel_y is not None else ("delta" if classification else "rbf")
    info: Dict[str, Any] = {"kernel_x": str(config.kernel_x), "kernel_y": str(y_spec)}

    def x_kernel(points):
        bandwidth = resolve_bandwidth(config.bandwidth_x, points, sub, seed)
        info["bandwidth_x"] = bandwidth
        return make_kernel(config.kernel_x, bandwidth)

    def y_kernel():
        bandwidth = None if classification else resolve_bandwidth(config.bandwidth_y, data.ys, sub, seed)
        info["bandwidth_y"] = bandwidth
        return make_kernel(y_spec, bandwidth if bandwidth is not None else 1.0)

    blocks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if variant == "sum":
        if config.alpha_x > 0:
            kx = x_kernel(data.xs)
            blocks["x"] = (kx(data.xs, data.xs), kx.mean_cross(data.xs, data.xr))
        if config.alpha_y > 0:
            ky = y_kernel()
            blocks["y"] = (ky(data.ys, data.ys), ky.mean_cross(data.ys, data.yr))
    elif config.joint_kernel == "product":
        kx, ky = x_kernel(data.xs), y_kernel()
        blocks["z"] = (
            kx(data.xs, data.xs) * ky(data.ys, data.ys),
            _product_mean_cross(kx, ky, data.xs, data.ys, data.xr, data.yr),
        )
    else:
        zs = np.hstack([data.xs, _y_features(data.ys, data.n_classes, config.y_scale)])
        zr = np.hstack([data.xr, _y_features(data.yr, data.n_classes, config.y_scale)])
        kz = x_kernel(zs)
        blocks["z"] = (kz(zs, zs), kz.mean_cross(zs, zr))
    info["joint_kernel"] = config.joint_kernel if variant == "joint" else None
    return KernelTerms(variant, blocks, info)


def _make_psd(Q: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Symmetrize and, if needed, clip negative eigenvalues; returns (Q, clipped)."""
    Q = (Q + Q.T) / 2.0
    if not np.all(np.isfinite(Q)):
        raise ValueError("Quadratic form contains non-finite values.")
    try:
        np.linalg.cholesky(Q + 1e-10 * np.eye(len(Q)) * max(1.0, float(np.max(np.abs(np.diag(Q))))))
        return Q, False
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(Q)
        fixed = (vectors * np.clip(values, 0.0, None)) @ vectors.T
        return (fixed + fixed.T) / 2.0, True


def _summaries(w: np.ndarray) -> Dict[str, float]:
    n = len(w)
    top = max(1, math.ceil(0.01 * n))
    return {
        "ess": float(1.0 / np.sum(w ** 2)),
        "top1pct_mass": float(np.sort(w)[-top:].sum()),
        "weight_sum": float(w.sum()),
        "max_weight": float(w.max()),
    }


def solve_kmm_alignment(
    terms: KernelTerms,
    L: np.ndarray,
    r: np.ndarray,
    config: KMMAlignmentConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Solve the simplex-constrained problem; raises ``RuntimeError`` if the solver fails."""
    n, n_models = L.shape
    if n_models == 0 or len(r) != n_models:
        raise ValueError("L must be (n, M) with M >= 1 and r must have length M.")
    alphas = {"x": config.alpha_x, "y": config.alpha_y, "z": config.alpha_z}
    blocks = {name: block for name, block in terms.blocks.items() if alphas[name] > 0}
    u = np.full(n, 1.0 / n)
    Lt = L.T
    C = centering_matrix(n_models)
    Cr = C @ r
    CLt = C @ Lt
    free_gamma = config.align_scale == "free_gamma"

    def mmd(name: str, w: np.ndarray) -> float:
        K, kappa = blocks[name]
        return float(w @ K @ w - 2.0 * kappa @ w)

    def align(w: np.ndarray) -> float:
        if not free_gamma:
            return float(np.sum((r - Lt @ w) ** 2))
        denominator = float(Cr @ Cr)
        gamma = max(0.0, float((CLt @ w) @ Cr) / denominator) if denominator > 1e-15 else 0.0
        return float(np.sum((CLt @ w - gamma * Cr) ** 2))

    def term_values(w: np.ndarray) -> Dict[str, float]:
        values = {f"mmd_{name}": mmd(name, w) for name in blocks}
        values["align"] = align(w)
        values["uniform"] = float(np.sum((w - u) ** 2))
        values["total"] = (
            sum(alphas[name] * values[f"mmd_{name}"] for name in blocks)
            + config.rho * values["align"] + config.lam_uniform * values["uniform"]
        )
        return values

    before = term_values(u)
    coef = {name: alphas[name] for name in blocks}
    rho = config.rho
    if config.normalize_terms:
        # The uniform penalty is zero at u, so it is left unnormalized.
        def scale(value: float) -> float:
            return abs(value) if abs(value) > 1e-12 else 1.0

        coef = {name: alphas[name] / scale(before[f"mmd_{name}"]) for name in blocks}
        rho = config.rho / scale(before["align"])

    Q = config.lam_uniform * np.eye(n)
    linear = -2.0 * config.lam_uniform * u
    for name, (K, kappa) in blocks.items():
        Q = Q + coef[name] * K
        linear = linear - 2.0 * coef[name] * kappa
    Q, clipped = _make_psd(Q)

    w = cp.Variable(n)
    objective = cp.quad_form(w, cp.psd_wrap(Q)) + linear @ w
    if rho > 0:
        if free_gamma:
            gamma = cp.Variable(nonneg=True)
            objective = objective + rho * cp.sum_squares(CLt @ w - gamma * Cr)
        else:
            objective = objective + rho * cp.sum_squares(Lt @ w - r)
    problem = cp.Problem(cp.Minimize(objective), [w >= 0, cp.sum(w) == 1])
    problem.solve(solver=SOLVER)
    logger.info("KMM-alignment solve: solver=%s status=%s n=%d M=%d", SOLVER, problem.status, n, n_models)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        raise RuntimeError(f"KMM-alignment solver {SOLVER} failed: status='{problem.status}'.")

    weights = np.clip(np.asarray(w.value, dtype=float), 0.0, None)
    weights = weights / weights.sum()
    diagnostics: Dict[str, Any] = {
        "variant": terms.variant,
        "solver": SOLVER,
        "solver_status": problem.status,
        "psd_clipped": clipped,
        "n_synth": n,
        "n_models": n_models,
        "align_scale": config.align_scale,
        "normalize_terms": config.normalize_terms,
        "terms_before": before,
        "terms_after": term_values(weights),
        # The generator was trained on data that includes the calibration holdout.
        "generator_saw_calibration_holdout": True,
        **terms.info,
        **_summaries(weights),
    }
    return weights, diagnostics


class KMMAlignmentCalibrator:
    """Calibrator exposing the same interface as the loss-matrix calibrators."""

    def __init__(
        self,
        variant: str = "sum",
        config: Union[KMMAlignmentConfig, Mapping[str, Any], None] = None,
        task_type: str = "regression",
        loss_type: str = "mse",
        verbose: bool = False,
        **overrides: Any,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got '{variant}'.")
        if not isinstance(config, KMMAlignmentConfig):
            config = KMMAlignmentConfig.from_mapping(config)
        self.config = replace(config, **overrides) if overrides else config
        self.variant = variant
        self.task_type = task_type
        self.loss_type = loss_type
        self.verbose = verbose
        self._loss_helper = SyntheticDataCalibrator(
            verbose=False, task_type=task_type, loss_type=loss_type
        )
        self.weights: Optional[np.ndarray] = None
        self.loss_matrix: Optional[np.ndarray] = None
        self.real_losses: Optional[np.ndarray] = None
        self.diagnostics_: Dict[str, Any] = {}
        self.fitted = False

    def fit(
        self,
        calibration_models,
        X_synth: pd.DataFrame,
        y_synth: pd.Series,
        X_real_val: pd.DataFrame,
        y_real_val: pd.Series,
    ) -> None:
        if len(calibration_models) == 0:
            raise ValueError("At least one calibration model is required.")
        L = np.column_stack([
            self._loss_helper._compute_sample_losses(model, X_synth, y_synth)
            for model in calibration_models
        ])
        r = np.array([
            self._loss_helper._compute_real_loss(model, X_real_val, y_real_val)
            for model in calibration_models
        ])
        self.fit_arrays(L, r, X_synth, y_synth, X_real_val, y_real_val)

    def fit_arrays(
        self,
        L: np.ndarray,
        r: np.ndarray,
        X_synth,
        y_synth,
        X_real_val,
        y_real_val,
        terms: Optional[KernelTerms] = None,
    ) -> None:
        """Fit from precomputed ``L``/``r`` (and optionally cached kernel terms)."""
        L = np.asarray(L, dtype=float)
        r = np.asarray(r, dtype=float)
        if terms is None:
            data = prepare_data(X_synth, y_synth, X_real_val, y_real_val, self.task_type)
            terms = build_kernel_terms(self.config, self.variant, data, self.task_type)
        self.weights, self.diagnostics_ = solve_kmm_alignment(terms, L, r, self.config)
        self.loss_matrix, self.real_losses = L, r
        self.fitted = True
        if self.verbose:
            print(f"  KMM-alignment ({self.variant}): ESS={self.diagnostics_['ess']:.1f}, "
                  f"status={self.diagnostics_['solver_status']}")

    def evaluate_calibrated_loss(self, model, X_synth: pd.DataFrame, y_synth: pd.Series) -> float:
        if not self.fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        return float(self._loss_helper._compute_sample_losses(model, X_synth, y_synth) @ self.weights)

    def compute_weights_for_samples(self, y_synth: Optional[pd.Series] = None) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        return self.weights.copy()
