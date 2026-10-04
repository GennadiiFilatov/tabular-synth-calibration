import logging
import math
from dataclasses import dataclass, fields, replace
from typing import Mapping, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple
from scipy.optimize import minimize, Bounds
import cvxpy as cp
from cvxopt import matrix, solvers
from xgboost import XGBClassifier
from .kernel_registry import KernelSpec, make_kernel, resolve_bandwidth

MAX_LOG_LOSS = 5.0
logger = logging.getLogger(__name__)

class SyntheticDataCalibrator:
    """
    Calibration of synthetic samples using sample-level losses.
    Supports both classification and regression tasks.
    
    Solves the constrained optimization problem:
        w = argmin ||l_r - L^T @ w||^2 + λ||w||^2
        
    Subject to:
        w >= 0  (non-negativity constraint)
    
    Where:
        - L[i, m] is the loss of model m on synthetic sample i (shape: n_synth x M)
        - l_r[m] is the average loss of model m on real validation data (shape: M,)
        - w[i] is the weight for synthetic sample i (shape: n_synth,)
    """

    def __init__(self, lambda_reg: float = 0.1, verbose: bool = True, task_type: str = 'classification', 
                 loss_type: str = 'log_loss', use_sample_wise_loss: bool = True, cl_type: str = 'straight',
                 regression_n_bins: int = 10):
        """
        Args:
            lambda_reg: Regularization strength (λ)
            verbose: Print logs
            task_type: 'classification' or 'regression'
            loss_type: Type of loss to use:
                - 'log_loss': Log-loss for classification (default)
                - 'accuracy': 0/1 loss for classification
                - 'mse': Mean Squared Error for regression
                - 'mae': Mean Absolute Error for regression
            use_sample_wise_loss: If True, compute per-sample losses
            cl_type: 'straight' (global) or 'per_class' (group-wise)
            regression_n_bins: Number of target bins when task_type='regression' and cl_type='per_class'
        """
        self.lambda_reg = lambda_reg
        self.verbose = verbose
        self.task_type = task_type
        self.loss_type = loss_type
        self.use_sample_wise_loss = use_sample_wise_loss
        self.regression_n_bins = max(2, int(regression_n_bins))
        self.group_bin_edges: Optional[np.ndarray] = None
        
        if cl_type != 'per_class':
            self.weights: np.ndarray = None
        else:
            self.weights: Dict[Any, np.ndarray] = {}
            self.sample_indices: Dict[Any, np.ndarray] = {}

        self.fitted = False
        self.cl_type = cl_type
        
        self.optimization_result = None
        self.loss_matrix: np.ndarray = None
        self.real_losses: np.ndarray = None
        self.final_loss: float = 0.0

    def _to_numpy_1d(self, y: Any) -> np.ndarray:
        """Convert targets to a flat numpy array."""
        if hasattr(y, 'values'):
            return np.asarray(y.values).reshape(-1)
        return np.asarray(y).reshape(-1)

    def _slice_target(self, y: Any, indices: np.ndarray) -> np.ndarray:
        """Slice target values by integer indices."""
        if hasattr(y, 'iloc'):
            return np.asarray(y.iloc[indices].values)
        y_arr = np.asarray(y)
        return y_arr[indices]

    def _assign_regression_bins(self, y: Any, bin_edges: np.ndarray) -> np.ndarray:
        """Assign continuous targets to integer bin ids."""
        y_arr = self._to_numpy_1d(y).astype(np.float64, copy=False)
        internal_edges = bin_edges[1:-1]
        return np.digitize(y_arr, internal_edges, right=True)

    def _prepare_per_class_groups(self, y_synth: Any, y_real: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Prepare shared group labels for per-class/per-bin calibration."""
        y_synth_arr = self._to_numpy_1d(y_synth)
        y_real_arr = self._to_numpy_1d(y_real)

        if self.task_type == 'regression':
            combined_targets = np.concatenate([
                y_synth_arr.astype(np.float64, copy=False),
                y_real_arr.astype(np.float64, copy=False)
            ])

            n_unique = len(np.unique(combined_targets))
            if n_unique <= 1:
                bin_edges = np.array([-np.inf, np.inf], dtype=np.float64)
            else:
                n_bins = min(self.regression_n_bins, n_unique)
                quantiles = np.linspace(0.0, 1.0, n_bins + 1)
                raw_edges = np.quantile(combined_targets, quantiles)
                unique_edges = np.unique(raw_edges)

                if len(unique_edges) < 2:
                    bin_edges = np.array([-np.inf, np.inf], dtype=np.float64)
                else:
                    bin_edges = unique_edges.astype(np.float64)
                    bin_edges[0] = -np.inf
                    bin_edges[-1] = np.inf

            self.group_bin_edges = bin_edges
            synth_groups = self._assign_regression_bins(y_synth_arr, bin_edges)
            real_groups = self._assign_regression_bins(y_real_arr, bin_edges)
        else:
            self.group_bin_edges = None
            synth_groups = y_synth_arr
            real_groups = y_real_arr

        shared_groups = np.intersect1d(np.unique(synth_groups), np.unique(real_groups))
        return synth_groups, real_groups, shared_groups

    def _compute_sample_losses(self, model, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """Compute per-sample losses for a model."""
        n_samples = len(X)
        y_arr = y.values if hasattr(y, 'values') else np.array(y)

        if self.loss_type == 'log_loss':
            if not hasattr(model, "predict_proba"):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            try:
                proba = model.predict_proba(X)
            except (ValueError, RuntimeError):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            if np.any(np.isnan(proba)):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            classes = model.classes_
            eps = 1e-15
            proba = np.clip(proba, eps, 1 - eps)

            sample_losses = np.full(n_samples, -np.log(eps), dtype=np.float64)

            for i in range(n_samples):
                true_label = y_arr[i]
                class_idx = np.where(classes == true_label)[0]
                if len(class_idx) == 0:
                    continue
                sample_losses[i] = -np.log(proba[i, class_idx[0]])
            
            sample_losses = np.clip(sample_losses, 0.0, MAX_LOG_LOSS)

            return sample_losses

        elif self.loss_type == 'accuracy':
            preds = model.predict(X)
            return (preds != y_arr).astype(np.float64)

        elif self.loss_type == 'mse':
            preds = model.predict(X)
            return ((preds - y_arr) ** 2).astype(np.float64)

        elif self.loss_type == 'mae':
            preds = model.predict(X)
            return np.abs(preds - y_arr).astype(np.float64)

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

    def _compute_real_loss(self, model, X_real: pd.DataFrame, y_real: pd.Series) -> float:
        """Compute average loss on real validation data."""
        sample_losses = self._compute_sample_losses(model, X_real, y_real)
        return np.mean(sample_losses)
    
    def _compute_real_var(self, model, X_real: pd.DataFrame, y_real: pd.Series) -> float:
        """Compute variance on real validation data."""
        sample_losses = self._compute_sample_losses(model, X_real, y_real)
        return np.var(sample_losses)

    def fit(self, 
            calibration_models: List[Any],
            X_synth: pd.DataFrame, y_synth: pd.Series,
            X_real_val: pd.DataFrame, y_real_val: pd.Series) -> None:
        """
        Fit calibration weights on entire synthetic sample set.
        
        Solves:
            w = argmin ||l_r - L^T @ w||^2 + λ||w||^2
            s.t. w >= 0
        """
        if self.cl_type != 'per_class':
            N = len(X_synth)
            M = len(calibration_models)
            
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"CALIBRATING SYNTHETIC SAMPLES")
                print(f"{'='*70}")
                print(f"  λ: {self.lambda_reg}, Loss: {self.loss_type}")
                print(f"  Calibration Models (M): {M}, Synthetic samples (N): {N}")
            
            L = np.zeros((N, M), dtype=np.float64)
            l_r = np.zeros(M, dtype=np.float64)
            
            for m, model in enumerate(calibration_models):
                if self.verbose:
                    print(f"  Model {m+1}/{M}...", end=" ")

                L[:, m] = self._compute_sample_losses(model, X_synth, y_synth)
                l_r[m] = self._compute_real_loss(model, X_real_val, y_real_val)

                if self.verbose:
                    print(f"synth_loss_mean={np.mean(L[:, m]):.4f}, real_loss={l_r[m]:.4f}")
            
            self.loss_matrix = L
            self.real_losses = l_r
            
            w_opt, opt_result = self._solve_constrained_optimization(L, l_r)
            
            self.weights = w_opt
            self.optimization_result = opt_result
            self.fitted = True
            
            residual = l_r - L.T @ w_opt
            self.final_loss = np.sum(residual ** 2) + self.lambda_reg * np.sum(w_opt ** 2)
            
            if self.verbose:
                print(f"  Final objective: {self.final_loss:.6f}")
                print(f"  Weight sum: {np.sum(w_opt):.6f}")
                print(f"  Non-zero weights: {np.sum(w_opt > 1e-6)}/{N}")
                print(f"  Max weight: {np.max(w_opt):.6f}")
        else:
            self.weights = {}
            self.sample_indices = {}

            synth_groups, real_groups, groups = self._prepare_per_class_groups(y_synth, y_real_val)

            if self.task_type == 'classification':
                group_name = 'Classes'
                header_name = 'CLASS'
            else:
                group_name = 'Target bins'
                header_name = 'BIN'

            if self.verbose:
                print(f"\n{'='*70}")
                print(f"CALIBRATING SYNTHETIC SAMPLES PER {header_name}")
                print(f"{'='*70}")
                print(f"  Regularization: {self.lambda_reg}")
                print(f"  Calibration models (M): {len(calibration_models)}")
                print(f"  Real training samples: {len(X_real_val)}")
                print(f"  Synthetic samples: {len(X_synth)}")
                print(f"  {group_name}: {len(groups)}")
                if self.task_type == 'regression' and self.group_bin_edges is not None:
                    print(f"  Requested bins: {self.regression_n_bins}, effective bins: {len(self.group_bin_edges) - 1}")
                print(f"{'='*70}\n")
            for group_label in groups:
                synth_indices = np.where(synth_groups == group_label)[0]
                real_indices = np.where(real_groups == group_label)[0]

                X_synth_c = X_synth.iloc[synth_indices]
                X_real_c = X_real_val.iloc[real_indices]
                y_synth_c = self._slice_target(y_synth, synth_indices)
                y_real_c = self._slice_target(y_real_val, real_indices)

                N_c = len(X_synth_c)
                M = len(calibration_models)

                if N_c == 0 or len(y_real_c) == 0:
                    if self.verbose:
                        singular_group_name = 'Class' if self.task_type == 'classification' else 'Bin'
                        print(f"  {singular_group_name} {group_label}: SKIPPED (empty)")
                    continue

                L = np.zeros((N_c, M))
                l_r = np.zeros(M)

                for m, model in enumerate(calibration_models):
                    if self.verbose:
                        print(f"  Model {m+1}/{M}...", end=" ")

                    L[:, m] = self._compute_sample_losses(model, X_synth_c, y_synth_c)
                    l_r[m] = self._compute_real_loss(model, X_real_c, y_real_c)

                    if self.verbose:
                        print(f"synth_loss_mean={np.mean(L[:, m]):.4f}, real_loss={l_r[m]:.4f}")
                
                w_opt, opt_result = self._solve_constrained_optimization(L, l_r)
                
                self.weights[group_label] = w_opt
                self.sample_indices[group_label] = synth_indices
                self.optimization_result = opt_result

                residual = l_r - L.T @ w_opt
                self.final_loss = np.sum(residual ** 2) + self.lambda_reg * np.sum(w_opt ** 2)
                    
                if self.verbose:
                    print(f"  Final objective: {self.final_loss:.6f}")
                    print(f"  Weight sum: {np.sum(w_opt):.6f}")
                    print(f"  Non-zero weights: {np.sum(w_opt > 1e-6)}/{N_c}")
                    print(f"  Max weight: {np.max(w_opt):.6f}")

            self.fitted = True



    def _solve_constrained_optimization(self, L: np.ndarray, l_r: np.ndarray) -> Tuple[np.ndarray, Any]:
        """Solve the constrained optimization problem."""
        N, M = L.shape
        
        def objective(w):
            residual = l_r - L.T @ w
            return np.sum(residual ** 2) + self.lambda_reg * np.sum(w ** 2)
        
        def gradient(w):
            return 2 * (L @ L.T @ w - L @ l_r + self.lambda_reg * w)
        
        def callback(xk):
            loss = objective(xk)
            loss_history.append(loss)
        
        w0 = np.ones(N) / N

        loss_history = []

        result = minimize(
            objective, w0,
            method='L-BFGS-B',
            jac=gradient,
            bounds=Bounds(lb=0.0, ub=1.0),
            callback=callback,
            options={
                'maxiter': 15000,
                'ftol': 1e-10,
                'gtol': 1e-8,
                'disp': False
            }
        )

        plt.semilogy(loss_history)
        plt.xlabel('Iteration')
        plt.ylabel('Loss (log scale)')
        plt.grid(True)
        plt.show()
        
        return result.x, result

    def evaluate_calibrated_loss(self, model: Any, X_synth: pd.DataFrame, 
                                  y_synth: pd.Series) -> float:
        """Evaluate weighted (calibrated) loss for a model on synthetic data."""
        if not self.fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        
        if self.cl_type != 'per_class':
            sample_losses = self._compute_sample_losses(model, X_synth, y_synth)
            return sample_losses.T @ self.weights
        else:
            sample_losses = self._compute_sample_losses(model, X_synth, y_synth)

            if self.task_type == 'regression':
                if self.group_bin_edges is None:
                    raise ValueError("Regression bins are not available. Call fit() first.")
                synth_groups = self._assign_regression_bins(y_synth, self.group_bin_edges)
            else:
                synth_groups = self._to_numpy_1d(y_synth)

            total_error_weighted = 0.0
            total_samples = 0
            
            for group_label, w_c in self.weights.items():
                mask = (synth_groups == group_label)
                n_samples = int(np.sum(mask))
                
                if n_samples == 0:
                    continue
                l_r = sample_losses[mask]

                if len(l_r) != len(w_c):
                    raise ValueError(f"MISMATCH for group {group_label}: {len(l_r)} != {len(w_c)}")
                
                calibrated_group_error_rate = np.dot(l_r, w_c)
                total_error_weighted += calibrated_group_error_rate * n_samples
                total_samples += n_samples
            
            if total_samples == 0:
                return 0.0

            return total_error_weighted / total_samples
        
    def compute_weights_for_samples(self, y_synth: pd.Series) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")

        if self.cl_type != 'per_class':
            if self.weights is None:
                raise ValueError("Weights are not available.")
            return self.weights.copy()

        weights = np.zeros(len(y_synth), dtype=np.float64)
        
        for class_label, w_c in self.weights.items():
            indices = self.sample_indices[class_label]
            
            if len(indices) != len(w_c):
                raise ValueError(f"MISMATCH: {len(indices)} != {len(w_c)}")
            
            weights[indices] = w_c
        
        return weights



class SyntheticBPRCalibrator:
    """Calibrate synthetic sample weights using a BPR-style objective.

    This calibrator learns a simplex-constrained weight vector over synthetic
    samples so that model ranking induced by weighted synthetic losses matches
    the ranking observed on real validation losses.

    The optimizer uses the following conventions:
    - Weights live on the probability simplex Δ^Ns (sum=1, w>=0)
    - Optimization uses projected gradient descent with simplex projection
    - Preference weights d_{(a,b)} = r_a - r_b (magnitude-aware)
    - Beta annealing from small to target value for stable convergence
    """

    def __init__(self, eps: float = 0.0, beta: float = 1.0, lambda_reg: float = 0.5, mu: float = 0.01, tau: float = 1.0, rho: float = 0.0,
                 alpha: float = 1.0, verbose: bool = False, task_type: str = 'classification', loss_type: str = 'log_loss'):
        """Initialize the BPR calibrator.

        Args:
            eps: Preference threshold for building pairwise model comparisons.
            beta: Sigmoid temperature for BPR margins.
            lambda_reg: L2 regularization strength on sample weights.
            mu: KL-regularization strength toward a uniform prior.
            tau: Temperature for converting real loss differences into probabilities.
            rho: Regularization strength for the centric matrix.
            verbose: Whether to print progress and diagnostics.
            task_type: Task type, either 'classification' or 'regression'.
            loss_type: Loss to compute per sample.
        """
        self.eps = eps
        self.beta = beta
        self.lambda_reg = lambda_reg
        self.mu = mu
        self.alpha = alpha
        self.tau = tau
        self.rho = rho

        self.task_type = task_type
        self.loss_type = loss_type

        self.verbose = verbose

        self.weights: np.ndarray = None
        self.fitted = False

        self.pref_set: np.ndarray = None
        self.diff_matrix: np.ndarray = None
        self.loss_matrix: np.ndarray = None
        self.real_losses: np.ndarray = None
        
        self.optimization_result = None
        self.final_loss: float = 0.0

    def _to_numpy_1d(self, y: Any) -> np.ndarray:
        if hasattr(y, 'values'):
            return np.asarray(y.values).reshape(-1)
        return np.asarray(y).reshape(-1)
    
    def _winsorize_loss_matrix(self, L: np.ndarray, q: float = 0.99) -> np.ndarray:
        upper = np.quantile(L, q, axis=0)
        return np.clip(L, 0.0, upper[np.newaxis, :])

    def _compute_sample_losses(self, model: Any, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        """Compute per-sample losses for a model."""
        n_samples = len(X)
        y_arr = y.values if hasattr(y, 'values') else np.array(y)

        if self.loss_type == 'log_loss':
            if not hasattr(model, "predict_proba"):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            try:
                proba = model.predict_proba(X)
            except (ValueError, RuntimeError):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            if np.any(np.isnan(proba)):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            classes = model.classes_
            eps = 1e-7
            proba = np.clip(proba, eps, 1 - eps)

            #sample_losses = np.full(n_samples, -np.log(eps), dtype=np.float64)

            n_classes = len(classes)
            sample_losses = np.full(n_samples, -np.log(1.0 / n_classes), dtype=np.float64)

            for i in range(n_samples):
                true_label = y_arr[i]
                class_idx = np.where(classes == true_label)[0]
                if len(class_idx) == 0:
                    continue
                sample_losses[i] = -np.log(proba[i, class_idx[0]])
            
            sample_losses = np.clip(sample_losses, 0.0, MAX_LOG_LOSS)

            return sample_losses

        elif self.loss_type == 'accuracy':
            preds = model.predict(X)
            return (preds != y_arr).astype(np.float64)

        elif self.loss_type == 'mse':
            preds = model.predict(X)
            return ((preds - y_arr) ** 2).astype(np.float64)

        elif self.loss_type == 'mae':
            preds = model.predict(X)
            return np.abs(preds - y_arr).astype(np.float64)

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

    def _compute_real_loss(self, model: Any, X_real: pd.DataFrame, y_real: pd.Series) -> float:
        sample_losses = self._compute_sample_losses(model, X_real, y_real)
        return np.mean(sample_losses)

    def _build_pref_set(self, r: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray]:
        """Build pairwise model preferences from real-data losses.

        Convention: (a, b) means model a is WORSE than model b on real data
        (r_a > r_b + eps), so a correct weighting should give
        s_a(w) > s_b(w), i.e., weighted synthetic loss of a > b.

        D_{(a,b), i} = L_{i,b} - L_{i,a}
        A positive margin Dw > 0 means the weighting correctly preserves order.
        """
        m_models = len(r)
        pref_pairs_list: List[Tuple[int, int]] = []
        d_list: List[float] = []

        for a in range(m_models):
            for b in range(m_models):
                if a == b:
                    continue
                if r[a] > r[b] + eps:
                    pref_pairs_list.append((a, b))
                    d_list.append(float(1.0))
                    # d_list.append(float(r[a] - r[b]))

        if len(pref_pairs_list) == 0:
            if self.verbose:
                print("  WARNING: Empty preference set after eps filtering; "
                      "falling back to all ordered pairs.")
            for a in range(m_models):
                for b in range(m_models):
                    if r[a] > r[b]:
                        pref_pairs_list.append((a, b))
                        d_list.append(max(float(r[a] - r[b]), 1e-8))
            if len(pref_pairs_list) == 0:
                # All models have identical real loss — no ordering signal
                for a in range(m_models):
                    for b in range(a + 1, m_models):
                        pref_pairs_list.append((a, b))
                d_list = [1.0] * len(pref_pairs_list)

        d = np.asarray(d_list, dtype=np.float64)

        if len(pref_pairs_list) > 0:
            pref_pairs = np.asarray(pref_pairs_list, dtype=np.int64)
        else:
            pref_pairs = np.empty((0, 2), dtype=np.int64)
            d = np.empty((0,), dtype=np.float64)

        self.pref_set = pref_pairs
        return pref_pairs, d

    def _build_diff_matrix(self, L: np.ndarray, pref_pairs: np.ndarray) -> np.ndarray:
        """Build BPR difference matrix.

        D_{(a,b), i} = L_{i,b} - L_{i,a}

        Positive margin D @ w > 0 means correct ordering is preserved.
        """
        if pref_pairs.size == 0:
            D = np.zeros((0, L.shape[0]), dtype=np.float64)
        else:
            a_idx = pref_pairs[:, 0]
            b_idx = pref_pairs[:, 1]
            D = (L[:, b_idx] - L[:, a_idx]).T.astype(np.float64, copy=False)

        self.diff_matrix = D
        return D

    def _solve_bpr_optimization(self, L: np.ndarray, r: np.ndarray) -> Tuple[np.ndarray, List[float]]:
        """Solve BPR optimization via CVXPY interior-point method."""
        n_samples, M = L.shape
        if n_samples <= 0:
            raise ValueError("Synthetic dataset must contain at least one sample.")

        pref_pairs, d = self._build_pref_set(r, self.eps)
        D = self._build_diff_matrix(L, pref_pairs)

        u        = 1.0 / n_samples
        log_u    = np.log(u)
        omega    = np.ones_like(d)
        p        = 1.0 / (1.0 + np.exp(d / (np.median(d) * self.tau + 1e-8)))

        # Centric matrix
        C          = np.eye(M) - np.ones((M, M)) / M
        Cr         = C @ r
        Cr_norm_sq = Cr @ Cr

        # Fixed scale (computed from uniform w0)
        w0          = np.ones(n_samples) / n_samples
        margins0    = D @ w0
        fixed_scale = np.median(np.abs(margins0)) * self.beta + 1e-8

        w = cp.Variable(n_samples, nonneg=True)   # w ∈ [0, 1]

        # ---- BPR loss ----
        logits = (1.0 / fixed_scale) * (D @ w)
        bpr_loss = cp.sum(
            cp.multiply(omega,
                cp.multiply(p,       cp.logistic(-logits)) +
                cp.multiply(1.0 - p, cp.logistic( logits))
            )
        )

        # ---- L2 loss ----
        l2_loss = self.lambda_reg * cp.sum_squares(w)

        # ---- KL loss ----
        kl_loss = 0
        if self.mu > 0:
            kl_loss = self.mu * (-cp.sum(cp.entr(w)) - log_u * cp.sum(w))

        # ---- Alignment loss ----
        align_loss = 0
        if self.rho > 0 and Cr_norm_sq > 1e-15:
            gamma = cp.Variable(nonneg=True)
            CL = C @ L.T
            residual = CL @ w - gamma * Cr
            align_loss = self.rho * cp.sum_squares(residual)


        total_loss  = bpr_loss + l2_loss + kl_loss + align_loss
        constraints = [w >= 0, w <= 1.0]

        prob = cp.Problem(cp.Minimize(total_loss), constraints)
        prob.solve(
            solver=cp.SCS,
            eps=1e-6,
            max_iters=50000,
            acceleration_lookback=10,
            verbose=False,
        )

        if prob.status not in ('optimal', 'optimal_inaccurate'):
            raise RuntimeError(
                f"CVXPY solver failed: status='{prob.status}'. "
                "Try solver=cp.SCS or increase max_iter."
            )

        w_opt = w.value
        loss_history = [float(prob.value)]

        self.optimization_result = {'final_w': w_opt, 'loss_history': loss_history}
        return w_opt, loss_history

    def fit(self,
            calibration_models: List[Any],
            X_synth: pd.DataFrame, y_synth: pd.Series,
            X_real_val: pd.DataFrame, y_real_val: pd.Series) -> None:
        """Fit BPR calibration weights on synthetic samples."""
        n_samples = len(X_synth)
        n_models = len(calibration_models)

        if n_samples <= 0:
            raise ValueError("Synthetic dataset must contain at least one sample.")
        if n_models <= 0:
            raise ValueError("At least one calibration model is required.")

        if self.verbose:
            print(f"\n{'='*70}")
            print("CALIBRATING SYNTHETIC SAMPLES (BPR)")
            print(f"{'='*70}")
            print(f"  Calibration Models (M): {n_models}, Synthetic samples (Ns): {n_samples}")
            print(f"  eps: {self.eps}, beta: {self.beta}, lambda: {self.lambda_reg}, mu: {self.mu}, alpha: {self.alpha}")

        L = np.zeros((n_samples, n_models), dtype=np.float64)
        r = np.zeros(n_models, dtype=np.float64)

        for m, model in enumerate(calibration_models):
            if self.verbose:
                print(f"  Model {m+1}/{n_models}...", end=" ")

            L[:, m] = self._compute_sample_losses(model, X_synth, y_synth)
            r[m] = self._compute_real_loss(model, X_real_val, y_real_val)

            if self.verbose:
                print(f"synth_loss_mean={np.mean(L[:, m]):.4f}, real_loss={r[m]:.4f}")

        w_opt, loss_history = self._solve_bpr_optimization(L, r)

        self.weights = w_opt
        self.loss_matrix = L
        self.real_losses = r
        self.fitted = True
        self.final_loss = float(loss_history[-1]) if len(loss_history) > 0 else 0.0

        if len(loss_history) > 1:
            plt.figure(figsize=(8, 4))
            plt.semilogy(loss_history)
            plt.xlabel('Checkpoint')
            plt.ylabel('Loss (log scale)')
            plt.title('BPR Optimization Convergence')
            plt.grid(True)
            plt.tight_layout()
            plt.show()

        if self.verbose:
            print(f"  Final objective: {self.final_loss:.6f}")
            print(f"  Non-zero weights: {np.sum(self.weights > 1e-8)}/{n_samples}")
            print(f"  Weight sum: {np.sum(self.weights):.6f}")
            print(f"  Max weight: {np.max(self.weights):.6f}")

    def evaluate_calibrated_loss(self, model: Any, X_synth: pd.DataFrame,
                                 y_synth: pd.Series) -> float:
        """Evaluate weighted synthetic loss for a model.

        Since weights live on the simplex (sum=1), this returns an expectation
        under the reweighted synthetic distribution — directly comparable
        to mean losses.
        """
        if not self.fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")

        sample_losses = self._compute_sample_losses(model, X_synth, y_synth)
        return float(sample_losses @ self.weights)

    def compute_weights_for_samples(self, y_synth: Optional[pd.Series] = None) -> np.ndarray:
        if not self.fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        if self.weights is None:
            raise ValueError("Weights are not available.")
        return self.weights.copy()


class SyntheticDensityCalibration:
    """Calibrate synthetic samples using density ratio estimation.

    Uses an XGBoost classifier to distinguish real (y=1) from synthetic (y=0)
    samples, then converts the predicted likelihood ratio into sample weights.
    """

    def __init__(
        self,
        method: str = "xgboost",
        xgb_n_estimators: int = 300,
        xgb_max_depth: int = 6,
        xgb_learning_rate: float = 0.1,
        xgb_subsample: float = 1.0,
        xgb_colsample_bytree: float = 1.0,
        xgb_reg_lambda: float = 1.0,
        xgb_reg_alpha: float = 0.0,
        xgb_tree_method: str = "hist",
        xgb_n_jobs: int = -1,
        random_state: Optional[int] = None,
        verbose: bool = False,
        task_type: str = "classification",
        loss_type: str = "log_loss",
    ) -> None:
        self.method = method
        self.xgb_n_estimators = xgb_n_estimators
        self.xgb_max_depth = xgb_max_depth
        self.xgb_learning_rate = xgb_learning_rate
        self.xgb_subsample = xgb_subsample
        self.xgb_colsample_bytree = xgb_colsample_bytree
        self.xgb_reg_lambda = xgb_reg_lambda
        self.xgb_reg_alpha = xgb_reg_alpha
        self.xgb_tree_method = xgb_tree_method
        self.xgb_n_jobs = xgb_n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.task_type = task_type
        self.loss_type = loss_type

        self.classifier = None
        self.weights: Optional[np.ndarray] = None
        self.fitted = False

    def _build_classifier(self):
        if self.method != "xgboost":
            raise ValueError(f"Unknown density method: {self.method}")
        return XGBClassifier(
            n_estimators=self.xgb_n_estimators,
            max_depth=self.xgb_max_depth,
            learning_rate=self.xgb_learning_rate,
            subsample=self.xgb_subsample,
            colsample_bytree=self.xgb_colsample_bytree,
            reg_lambda=self.xgb_reg_lambda,
            reg_alpha=self.xgb_reg_alpha,
            tree_method=self.xgb_tree_method,
            n_jobs=self.xgb_n_jobs,
            random_state=self.random_state,
            objective="binary:logistic",
            eval_metric="logloss",
            verbosity=0,
        )

    def _compute_sample_losses(self, model: Any, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        n_samples = len(X)
        y_arr = y.values if hasattr(y, "values") else np.array(y)

        if self.loss_type == "log_loss":
            if not hasattr(model, "predict_proba"):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            try:
                proba = model.predict_proba(X)
            except (ValueError, RuntimeError):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            if np.any(np.isnan(proba)):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            classes = model.classes_
            eps = 1e-15
            proba = np.clip(proba, eps, 1 - eps)

            sample_losses = np.full(n_samples, -np.log(eps), dtype=np.float64)

            for i in range(n_samples):
                true_label = y_arr[i]
                class_idx = np.where(classes == true_label)[0]
                if len(class_idx) == 0:
                    continue
                sample_losses[i] = -np.log(proba[i, class_idx[0]])
            
            sample_losses = np.clip(sample_losses, 0.0, MAX_LOG_LOSS)

            return sample_losses

        if self.loss_type == "accuracy":
            preds = model.predict(X)
            return (preds != y_arr).astype(np.float64)

        if self.loss_type == "mse":
            preds = model.predict(X)
            return ((preds - y_arr) ** 2).astype(np.float64)

        if self.loss_type == "mae":
            preds = model.predict(X)
            return np.abs(preds - y_arr).astype(np.float64)

        raise ValueError(f"Unknown loss_type: {self.loss_type}")

    def fit(self, X_real: pd.DataFrame, X_synth: pd.DataFrame) -> np.ndarray:
        n_real = len(X_real)
        n_synth = len(X_synth)

        if n_real <= 0 or n_synth <= 0:
            raise ValueError("Both real and synthetic datasets must be non-empty.")
        if X_real.shape[1] != X_synth.shape[1]:
            raise ValueError("Real and synthetic feature dimensions do not match.")

        X = np.vstack([X_real, X_synth])
        y = np.concatenate([np.ones(n_real, dtype=int), np.zeros(n_synth, dtype=int)])

        clf = self._build_classifier()
        clf.fit(X, y)

        proba = clf.predict_proba(X_synth)
        classes = clf.classes_
        
        class_to_idx = {label: idx for idx, label in enumerate(classes)}

        if 1 not in class_to_idx or 0 not in class_to_idx:
            raise RuntimeError("Density classifier did not learn both classes.")

        p_real = proba[:, class_to_idx[1]]
        p_real = np.clip(p_real, 1e-7, 1 - 1e-7)

        eps = 1e-10
        log_weights = (
            np.log(p_real) - np.log(1.0 - p_real)  # = sigma_inv(p_real)
            + np.log(float(n_real) / float(n_synth))
        )

        log_weights = np.clip(log_weights, -20.0, 20.0)

        weights = np.exp(log_weights)
        weight_sum = float(np.sum(weights))

        if not np.isfinite(weight_sum) or weight_sum <= 0:
            weights = np.full(n_synth, 1.0 / n_synth, dtype=np.float64)
        else:
            weights = weights / weight_sum

        self.classifier = clf
        self.weights = weights.astype(np.float64, copy=False)
        self.fitted = True

        if self.verbose:
            print("\n" + "=" * 70)
            print("CALIBRATING SYNTHETIC SAMPLES (DENSITY RATIO)")
            print("=" * 70)
            print(f"  Method: {self.method}, real={n_real}, synth={n_synth}")
            print(f"  Weight sum: {self.weights.sum():.6f}")
            print(f"  Max weight: {self.weights.max():.6f}")

        return self.weights

    def calibrated_risk(self, h_losses_synth: np.ndarray) -> float:
        if not self.fitted or self.weights is None:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        return float(np.dot(self.weights, h_losses_synth))

    def evaluate_calibrated_loss(self, model: Any, X_synth: pd.DataFrame, y_synth: pd.Series) -> float:
        if not self.fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        sample_losses = self._compute_sample_losses(model, X_synth, y_synth)
        return float(sample_losses @ self.weights)

    def compute_weights_for_samples(self, y_synth: Optional[pd.Series] = None) -> np.ndarray:
        if not self.fitted or self.weights is None:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        return self.weights.copy()


VARIANTS = ("sum", "joint")
SOLVER = "CLARABEL"
_ALIGN_SCALES = ("none", "free_gamma")
_JOINT_KERNELS = ("product", "concat")


@dataclass(frozen=True)
class KMMAlignmentConfig:
    """Hyperparameters for the KMM-alignment calibrator."""

    alpha_x: float = 1.0
    alpha_y: float = 1.0
    alpha_z: float = 1.0
    rho: float = 1.0
    lam_uniform: float = 0.1
    kernel_x: KernelSpec = "rbf"
    kernel_y: Optional[KernelSpec] = None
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
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown KMM-alignment hyperparameters: {sorted(unknown)}.")
        return cls(**values)


def centering_matrix(n_models: int) -> np.ndarray:
    """Return the BPR-style centering matrix ``I - 11'/M``."""
    return np.eye(n_models) - np.ones((n_models, n_models)) / n_models


@dataclass
class PreparedData:
    xs: np.ndarray
    xr: np.ndarray
    ys: np.ndarray
    yr: np.ndarray
    n_classes: Optional[int]


def prepare_data(X_synth, y_synth, X_real, y_real, task_type: str) -> PreparedData:
    """Scale features and regression targets on the combined train-side data."""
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
        return PreparedData(
            xs, xr, ((ys - y_mean) / y_scale)[:, None],
            ((yr - y_mean) / y_scale)[:, None], None,
        )
    classes = np.unique(np.concatenate([yr, ys]))
    return PreparedData(
        xs, xr,
        np.searchsorted(classes, ys)[:, None],
        np.searchsorted(classes, yr)[:, None],
        len(classes),
    )


@dataclass
class KernelTerms:
    """Kernel blocks ``name -> (K, kappa)`` and associated metadata."""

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
    """Build dense synthetic Gram matrices and blocked synthetic/real means."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got '{variant}'.")
    subsample, seed = config.bandwidth_subsample, config.seed
    classification = task_type != "regression"
    y_spec = config.kernel_y if config.kernel_y is not None else ("delta" if classification else "rbf")
    info: Dict[str, Any] = {"kernel_x": str(config.kernel_x), "kernel_y": str(y_spec)}

    def x_kernel(points):
        bandwidth = resolve_bandwidth(config.bandwidth_x, points, subsample, seed)
        info["bandwidth_x"] = bandwidth
        return make_kernel(config.kernel_x, bandwidth)

    def y_kernel():
        bandwidth = None if classification else resolve_bandwidth(config.bandwidth_y, data.ys, subsample, seed)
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
    """Symmetrize and clip negative eigenvalues if required."""
    Q = (Q + Q.T) / 2.0
    if not np.all(np.isfinite(Q)):
        raise ValueError("Quadratic form contains non-finite values.")
    try:
        jitter = 1e-10 * max(1.0, float(np.max(np.abs(np.diag(Q)))))
        np.linalg.cholesky(Q + jitter * np.eye(len(Q)))
        return Q, False
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(Q)
        fixed = (vectors * np.clip(values, 0.0, None)) @ vectors.T
        return (fixed + fixed.T) / 2.0, True


def _alignment_weight_summaries(weights: np.ndarray) -> Dict[str, float]:
    n = len(weights)
    top = max(1, math.ceil(0.01 * n))
    return {
        "ess": float(1.0 / np.sum(weights ** 2)),
        "top1pct_mass": float(np.sort(weights)[-top:].sum()),
        "weight_sum": float(weights.sum()),
        "max_weight": float(weights.max()),
    }


def solve_kmm_alignment(
    terms: KernelTerms,
    L: np.ndarray,
    r: np.ndarray,
    config: KMMAlignmentConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Solve the selected calibration objective on the simplex with CLARABEL."""
    L, r = np.asarray(L, dtype=float), np.asarray(r, dtype=float)
    if L.ndim != 2:
        raise ValueError("L must be a two-dimensional (n, M) loss matrix.")
    n, n_models = L.shape
    if n == 0 or n_models == 0 or len(r) != n_models:
        raise ValueError("L must be non-empty with shape (n, M), and r must have length M.")
    alphas = {"x": config.alpha_x, "y": config.alpha_y, "z": config.alpha_z}
    blocks = {name: block for name, block in terms.blocks.items() if alphas[name] > 0}
    u = np.full(n, 1.0 / n)
    Lt = L.T
    C = centering_matrix(n_models)
    Cr = C @ r
    CLt = C @ Lt
    free_gamma = config.align_scale == "free_gamma"

    def mmd(name: str, weights: np.ndarray) -> float:
        K, kappa = blocks[name]
        return float(weights @ K @ weights - 2.0 * kappa @ weights)

    def align(weights: np.ndarray) -> float:
        if not free_gamma:
            return float(np.sum((r - Lt @ weights) ** 2))
        denominator = float(Cr @ Cr)
        gamma = max(0.0, float((CLt @ weights) @ Cr) / denominator) if denominator > 1e-15 else 0.0
        return float(np.sum((CLt @ weights - gamma * Cr) ** 2))

    def term_values(weights: np.ndarray) -> Dict[str, float]:
        values = {f"mmd_{name}": mmd(name, weights) for name in blocks}
        values["align"] = align(weights)
        values["uniform"] = float(np.sum((weights - u) ** 2))
        values["total"] = (
            sum(alphas[name] * values[f"mmd_{name}"] for name in blocks)
            + config.rho * values["align"] + config.lam_uniform * values["uniform"]
        )
        return values

    before = term_values(u)
    coefficients = {name: alphas[name] for name in blocks}
    rho = config.rho
    if config.normalize_terms:
        def scale(value: float) -> float:
            return abs(value) if abs(value) > 1e-12 else 1.0

        coefficients = {name: alphas[name] / scale(before[f"mmd_{name}"]) for name in blocks}
        rho = config.rho / scale(before["align"])

    Q = config.lam_uniform * np.eye(n)
    linear = -2.0 * config.lam_uniform * u
    for name, (K, kappa) in blocks.items():
        Q += coefficients[name] * K
        linear -= 2.0 * coefficients[name] * kappa
    Q, clipped = _make_psd(Q)

    weights_var = cp.Variable(n)
    objective = cp.quad_form(weights_var, cp.psd_wrap(Q)) + linear @ weights_var
    if rho > 0:
        if free_gamma:
            gamma = cp.Variable(nonneg=True)
            objective += rho * cp.sum_squares(CLt @ weights_var - gamma * Cr)
        else:
            objective += rho * cp.sum_squares(Lt @ weights_var - r)
    problem = cp.Problem(cp.Minimize(objective), [weights_var >= 0, cp.sum(weights_var) == 1])
    problem.solve(solver=SOLVER)
    logger.info("KMM-alignment solve: solver=%s status=%s n=%d M=%d", SOLVER, problem.status, n, n_models)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or weights_var.value is None:
        raise RuntimeError(f"KMM-alignment solver {SOLVER} failed: status='{problem.status}'.")

    weights = np.clip(np.asarray(weights_var.value, dtype=float), 0.0, None)
    weight_sum = float(weights.sum())
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        raise RuntimeError("KMM-alignment solver returned invalid weights.")
    weights /= weight_sum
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
        "generator_saw_calibration_holdout": True,
        **terms.info,
        **_alignment_weight_summaries(weights),
    }
    return weights, diagnostics


class KMMAlignmentCalibrator:
    """Simplex-constrained calibration with sum or joint KMM alignment."""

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
        calibration_models: List[Any],
        X_synth: pd.DataFrame,
        y_synth: pd.Series,
        X_real_val: pd.DataFrame,
        y_real_val: pd.Series,
    ) -> None:
        if not calibration_models:
            raise ValueError("At least one calibration model is required.")
        L = np.column_stack([
            self._loss_helper._compute_sample_losses(model, X_synth, y_synth)
            for model in calibration_models
        ])
        r = np.asarray([
            self._loss_helper._compute_real_loss(model, X_real_val, y_real_val)
            for model in calibration_models
        ], dtype=float)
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
        """Fit from ``L``/``r`` or reuse precomputed kernel terms."""
        L, r = np.asarray(L, dtype=float), np.asarray(r, dtype=float)
        if L.ndim != 2 or L.shape[0] != len(X_synth) or L.shape[1] != len(r):
            raise ValueError("L must have shape (len(X_synth), len(r)).")
        if terms is None:
            data = prepare_data(X_synth, y_synth, X_real_val, y_real_val, self.task_type)
            terms = build_kernel_terms(self.config, self.variant, data, self.task_type)
        weights, diagnostics = solve_kmm_alignment(terms, L, r, self.config)
        self.weights = weights
        self.loss_matrix = L
        self.real_losses = r
        self.diagnostics_ = diagnostics
        self.fitted = True
        if self.verbose:
            print(
                f"  KMM-alignment ({self.variant}): ESS={diagnostics['ess']:.1f}, "
                f"status={diagnostics['solver_status']}"
            )

    def evaluate_calibrated_loss(self, model: Any, X_synth: pd.DataFrame, y_synth: pd.Series) -> float:
        if not self.fitted or self.weights is None:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        losses = self._loss_helper._compute_sample_losses(model, X_synth, y_synth)
        return float(losses @ self.weights)

    def compute_weights_for_samples(self, y_synth: Optional[pd.Series] = None) -> np.ndarray:
        if not self.fitted or self.weights is None:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        return self.weights.copy()


class PPICalibration:
    """PPI++ calibration for estimating model risk from small labeled data."""

    def __init__(
        self,
        task_type: str = "classification",
        loss_type: str = "log_loss",
        lambda_bounds: Tuple[float, float] = (0.0, 1.0),
        verbose: bool = False,
    ) -> None:
        self.task_type = task_type
        self.loss_type = loss_type
        self.lambda_bounds = lambda_bounds
        self.verbose = verbose

        self.last_lambda: Optional[float] = None
        self.last_components: Optional[Dict[str, float]] = None

    def _to_numpy_1d(self, y: Any) -> np.ndarray:
        if hasattr(y, "values"):
            return np.asarray(y.values).reshape(-1)
        return np.asarray(y).reshape(-1)

    def _compute_sample_losses(self, model: Any, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        n_samples = len(X)
        y_arr = y.values if hasattr(y, "values") else np.array(y)

        if self.loss_type == "log_loss":
            if not hasattr(model, "predict_proba"):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            try:
                proba = model.predict_proba(X)
            except (ValueError, RuntimeError):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            if np.any(np.isnan(proba)):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            classes = model.classes_
            eps = 1e-15
            proba = np.clip(proba, eps, 1 - eps)

            sample_losses = np.full(n_samples, -np.log(eps), dtype=np.float64)

            for i in range(n_samples):
                true_label = y_arr[i]
                class_idx = np.where(classes == true_label)[0]
                if len(class_idx) == 0:
                    continue
                sample_losses[i] = -np.log(proba[i, class_idx[0]])
            
            sample_losses = np.clip(sample_losses, 0.0, MAX_LOG_LOSS)

            return sample_losses

        if self.loss_type == "accuracy":
            preds = model.predict(X)
            return (preds != y_arr).astype(np.float64)

        if self.loss_type == "mse":
            preds = model.predict(X)
            return ((preds - y_arr) ** 2).astype(np.float64)

        if self.loss_type == "mae":
            preds = model.predict(X)
            return np.abs(preds - y_arr).astype(np.float64)

        raise ValueError(f"Unknown loss_type: {self.loss_type}")

    def _predict_annotator_confidence(
        self, annotator_model: Any, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Optional[np.ndarray]:
        
        eps = 1e-15

        if annotator_model is None or not hasattr(annotator_model, "predict_proba"):
            return None

        try:
            proba = annotator_model.predict_proba(X)
        except (ValueError, RuntimeError):
            return None

        if np.any(np.isnan(proba)):
            return None

        if y is None:
            return np.max(proba, axis=1)

        classes = getattr(annotator_model, "classes_", None)
        if classes is None:
            return np.max(proba, axis=1)

        y_arr = self._to_numpy_1d(y)
        confidences = np.empty(len(y_arr), dtype=np.float64)
        for i in range(len(y_arr)):
            class_idx = np.where(classes == y_arr[i])[0]
            if len(class_idx) == 0:
                confidences[i] = np.max(proba[i])
            else:
                confidences[i] = proba[i, class_idx[0]]
        return -np.log(np.clip(confidences, eps, 1 - eps))

    def optimize_lambda_ppi(
        self,
        losses_real: np.ndarray,
        e_hat_labeled: np.ndarray,
        e_hat_unlabeled: np.ndarray,
        n_unlabeled: int,
        n_labeled: int,
    ) -> float:
        losses_real = np.asarray(losses_real, dtype=np.float64).reshape(-1)
        e_hat_labeled = np.asarray(e_hat_labeled, dtype=np.float64).reshape(-1)
        e_hat_unlabeled = np.asarray(e_hat_unlabeled, dtype=np.float64).reshape(-1)

        if len(losses_real) == 0 or len(e_hat_unlabeled) == 0:
            raise ValueError("Real and synthetic losses must be non-empty.")
        if len(losses_real) != len(e_hat_labeled):
            raise ValueError("Labeled losses and E_hat_labeled size mismatch.")

        delta = losses_real - e_hat_labeled
        var_delta = float(np.var(delta))
        var_e = float(np.var(e_hat_unlabeled))

        cov_matrix = np.cov(losses_real, e_hat_labeled, bias=True)
        cov_term = float(cov_matrix[0, 1])

        denom = var_e + var_delta * float(n_unlabeled) / float(n_labeled)
        if denom <= 1e-12 or not np.isfinite(denom):
            lambda_opt = 0.0
        else:
            lambda_opt = cov_term / denom

        low, high = self.lambda_bounds
        if low > high:
            low, high = high, low

        lambda_opt = float(np.clip(lambda_opt, low, high))
        if not np.isfinite(lambda_opt):
            lambda_opt = 0.0

        return lambda_opt

    def ppi_calibrated_risk(
        self,
        h_eval: Any,
        X_synth: pd.DataFrame,
        y_synth: pd.Series,
        X_real_small: pd.DataFrame,
        y_real_small: pd.Series,
        annotator_model: Optional[Any] = None,
    ) -> float:
        n_synth = len(X_synth)
        n_real = len(X_real_small)

        if n_synth <= 0 or n_real <= 0:
            raise ValueError("Synthetic and real-small datasets must be non-empty.")

        losses_synth = self._compute_sample_losses(h_eval, X_synth, y_synth)
        losses_real = self._compute_sample_losses(h_eval, X_real_small, y_real_small)

        e_hat_unlabeled = None
        e_hat_labeled = None

        if annotator_model is not None and self.task_type == "classification":
            e_hat_unlabeled = self._predict_annotator_confidence(
                annotator_model, X_synth, y_synth
            )
            e_hat_labeled = self._predict_annotator_confidence(
                annotator_model, X_real_small, y_real_small
            )

        if e_hat_unlabeled is None or e_hat_labeled is None:
            e_hat_unlabeled = losses_synth
            e_hat_labeled = losses_real

        lambda_opt = self.optimize_lambda_ppi(
            losses_real,
            e_hat_labeled,
            e_hat_unlabeled,
            n_unlabeled=n_synth,
            n_labeled=n_real,
        )

        term1 = lambda_opt * float(np.mean(e_hat_unlabeled))
        term2 = float(np.mean(losses_real - lambda_opt * e_hat_labeled))
        calibrated_risk = term1 + term2

        self.last_lambda = lambda_opt
        self.last_components = {
            "term1": term1,
            "term2": term2,
            "lambda": lambda_opt,
            "n_synth": float(n_synth),
            "n_real": float(n_real),
        }

        if self.verbose:
            print(
                "PPI calibrated risk: "
                f"term1={term1:.6f}, term2={term2:.6f}, lambda={lambda_opt:.10f}"
            )

        return calibrated_risk

    def evaluate_calibrated_loss(
        self,
        model: Any,
        X_synth: pd.DataFrame,
        y_synth: pd.Series,
        X_real_small: pd.DataFrame,
        y_real_small: pd.Series,
        annotator_model: Optional[Any] = None,
    ) -> float:
        return self.ppi_calibrated_risk(
            h_eval=model,
            X_synth=X_synth,
            y_synth=y_synth,
            X_real_small=X_real_small,
            y_real_small=y_real_small,
            annotator_model=annotator_model,
        )


class SyntheticKMMCalibration:
    """Calibrate synthetic samples using Kernel Mean Matching (KMM).

        min_w  0.5 * w^T K w - kappa^T w
        s.t.   0 <= w_i <= B,  |sum(w_i) - n_synth| <= n_synth * eps

    on standardized features, then renormalizes so that weights sum to 1
    (matching the convention used by SyntheticDensityCalibration.fit,
    which returns `weights = weights / weights.sum()`), so
    evaluate_calibrated_loss / compute_weights_for_samples plug into the
    rest of this file's pipeline (and runner.py's `sample_losses @ weights`
    convention) without modification.
    """

    def __init__(
        self,
        kern: str = "rbf",
        B: float = 1000.0,
        eps: Optional[float] = None,
        sigma: Optional[float] = None,
        max_real_ref: int = 2000,
        max_synth_ref: int = 2000,
        random_state: Optional[int] = None,
        verbose: bool = False,
        task_type: str = "classification",
        loss_type: str = "log_loss",
    ) -> None:
        self.kern = kern
        self.B = B
        self.eps = eps
        self.sigma = sigma
        self.max_real_ref = max_real_ref
        self.max_synth_ref = max_synth_ref
        self.random_state = random_state
        self.verbose = verbose
        self.task_type = task_type
        self.loss_type = loss_type

        self.weights: Optional[np.ndarray] = None
        self.fitted = False
        self._mu = None
        self._sigma_scale = None

    def _to_numpy_1d(self, y: Any) -> np.ndarray:
        return y.values if hasattr(y, "values") else np.array(y)

    def _standardize(self, X_real: np.ndarray, X_synth: np.ndarray):
        stacked = np.vstack([X_real, X_synth])
        self._mu = stacked.mean(axis=0)
        self._sigma_scale = stacked.std(axis=0)
        self._sigma_scale[self._sigma_scale == 0] = 1.0
        return (X_real - self._mu) / self._sigma_scale, (X_synth - self._mu) / self._sigma_scale

    @staticmethod
    def _compute_rbf(X: np.ndarray, Z: np.ndarray, sigma: float) -> np.ndarray:
        K = np.zeros((X.shape[0], Z.shape[0]), dtype=float)
        for i, vx in enumerate(X):
            K[i, :] = np.exp(-np.sum((vx - Z) ** 2, axis=1) / (2.0 * sigma))
        return K

    @staticmethod
    def _adjust_sigma(data: np.ndarray) -> float:
        n = len(data)
        if n < 2:
            return 1.0
        # Compute pairwise squared distances
        pairwise_dists = np.sum((data[:, None] - data[None, :]) ** 2, axis=-1)
        median_dist = float(np.median(pairwise_dists))
        # Scale by log(n) as in original
        return median_dist / np.log(max(n, 2))

    def _compute_sample_losses(self, model: Any, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        n_samples = len(X)
        y_arr = self._to_numpy_1d(y)

        if self.loss_type == "log_loss":
            if not hasattr(model, "predict_proba"):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)
            try:
                proba = model.predict_proba(X)
            except (ValueError, RuntimeError):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)
            if np.any(np.isnan(proba)):
                preds = model.predict(X)
                return (preds != y_arr).astype(np.float64)

            classes = model.classes_
            eps = 1e-15
            proba = np.clip(proba, eps, 1 - eps)
            sample_losses = np.full(n_samples, -np.log(eps), dtype=np.float64)
            for i in range(n_samples):
                class_idx = np.where(classes == y_arr[i])[0]
                if len(class_idx) == 0:
                    continue
                sample_losses[i] = -np.log(proba[i, class_idx[0]])
            return np.clip(sample_losses, 0.0, MAX_LOG_LOSS)

        if self.loss_type == "accuracy":
            preds = model.predict(X)
            return (preds != y_arr).astype(np.float64)

        if self.loss_type == "mse":
            preds = model.predict(X)
            return ((preds - y_arr) ** 2).astype(np.float64)

        if self.loss_type == "mae":
            preds = model.predict(X)
            return np.abs(preds - y_arr).astype(np.float64)

        raise ValueError(f"Unknown loss_type: {self.loss_type}")

    def _solve_kmm_qp(self, Z_synth: np.ndarray, Z_real: np.ndarray) -> np.ndarray:
        """Solve the KMM QP using cvxopt, matching the original implementation.
        
        Solves:
            min_w  0.5 * w^T K w - kappa^T w
            s.t.   0 <= w_i <= B
                   |sum(w_i) - n_synth| <= n_synth * eps
        
        where:
            K = Kernel matrix over synthetic samples
            kappa = Kernel cross-product between synthetic and real samples
        """
        n_synth = Z_synth.shape[0]
        n_real = Z_real.shape[0]

        # Auto-compute eps if not provided
        eps = self.eps if self.eps is not None else max(1e-6, self.B / np.sqrt(n_synth))

        # Compute kernel matrix and cross-products
        if self.kern == "lin":
            K = Z_synth @ Z_synth.T
            kappa = np.sum((Z_synth @ Z_real.T) * float(n_synth) / float(n_real), axis=1)
        elif self.kern == "rbf":
            sigma = self.sigma if self.sigma is not None else self._adjust_sigma(Z_synth)
            K = self._compute_rbf(Z_synth, Z_synth, sigma=sigma)
            kappa = np.sum(self._compute_rbf(Z_synth, Z_real, sigma=sigma), axis=1) * float(n_synth) / float(n_real)
        else:
            raise ValueError(f"Unknown kernel '{self.kern}'. Expected 'lin' or 'rbf'.")

        # Convert to cvxopt matrix format (original uses cvxopt, not cvxpy)
        K = matrix(K, tc='d')
        kappa = matrix(kappa, tc='d')

        # Build constraint matrices for cvxopt QP solver
        # Constraints:
        #   1. sum(w) <= n_synth * (1 + eps)  =>  ones^T w <= n_synth(1+eps)
        #   2. sum(w) >= n_synth * (1 - eps)  =>  -ones^T w <= -n_synth(1-eps)
        #   3. w <= B  =>  w_i <= B
        #   4. w >= 0  =>  -w_i <= 0
        # In cvxopt, we write: G w <= h
        
        G = matrix(
            np.vstack([
                np.ones((1, n_synth)),      # sum(w) <= n_synth(1+eps)
                -np.ones((1, n_synth)),     # -sum(w) <= -n_synth(1-eps)
                np.eye(n_synth),            # w <= B
                -np.eye(n_synth)            # -w <= 0 (i.e., w >= 0)
            ]),
            tc='d'
        )
        h = matrix(
            np.hstack([
                n_synth * (1 + eps),        # sum(w) <= n_synth(1+eps)
                n_synth * (eps - 1),        # sum(w) >= n_synth(1-eps)
                self.B * np.ones(n_synth),  # w_i <= B
                np.zeros(n_synth)           # w_i >= 0
            ]),
            tc='d'
        )

        # Solve the QP: min_w 0.5 w^T K w - kappa^T w
        try:
            sol = solvers.qp(K, -kappa, G, h, verbose=False)
            coef = np.array(sol['x']).flatten()
            # Clip to ensure feasibility
            coef = np.clip(coef, 0, self.B)
            return coef
        except Exception as exc:
            if self.verbose:
                print(f"  KMM QP solver failed with {exc!r}; falling back to uniform weights.")
            return np.ones(n_synth)

    def fit(self, X_real: pd.DataFrame, X_synth: pd.DataFrame) -> np.ndarray:
        n_real = len(X_real)
        n_synth = len(X_synth)

        if n_real <= 0 or n_synth <= 0:
            raise ValueError("Both real and synthetic datasets must be non-empty.")
        if X_real.shape[1] != X_synth.shape[1]:
            raise ValueError("Real and synthetic feature dimensions do not match.")

        Xr = np.asarray(X_real, dtype=float)
        Xs = np.asarray(X_synth, dtype=float)
        Xr_std, Xs_std = self._standardize(Xr, Xs)

        Xr_fit = Xr_std
        Xs_fit = Xs_std
        raw_weights = self._solve_kmm_qp(Xs_fit, Xr_fit)

        full_weights = np.asarray(raw_weights, dtype=np.float64)

        weight_sum = float(np.sum(full_weights))
        if not np.isfinite(weight_sum) or weight_sum <= 0:
            full_weights = np.full(n_synth, 1.0 / n_synth, dtype=np.float64)
        else:
            full_weights = full_weights / weight_sum

        self.weights = full_weights
        self.fitted = True

        if self.verbose:
            print("\n" + "=" * 70)
            print("CALIBRATING SYNTHETIC SAMPLES (KMM)")
            print("=" * 70)
            print(f"  kern={self.kern}, B={self.B}, real_used={Xr_fit.shape[0]}, synth_used={len(Xs_fit)}")
            print(f"  Weight sum: {self.weights.sum():.6f}, max weight: {self.weights.max():.6f}")

        return self.weights

    def calibrated_risk(self, h_losses_synth: np.ndarray) -> float:
        if not self.fitted or self.weights is None:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        return float(np.dot(self.weights, h_losses_synth))

    def evaluate_calibrated_loss(self, model: Any, X_synth: pd.DataFrame, y_synth: pd.Series) -> float:
        if not self.fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        sample_losses = self._compute_sample_losses(model, X_synth, y_synth)
        return float(sample_losses @ self.weights)

    def compute_weights_for_samples(self, y_synth: Optional[pd.Series] = None) -> np.ndarray:
        if not self.fitted or self.weights is None:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        return self.weights.copy()