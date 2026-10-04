"""Positive semi-definite kernels and bandwidth rules for KMM-style calibration.

Every kernel maps two row-matrices ``A (n_a, d)`` and ``B (n_b, d)`` to a Gram
matrix ``(n_a, n_b)``. Compositions use non-negative weights, so all kernels
returned by :func:`make_kernel` are positive semi-definite.
"""

from __future__ import annotations

import math
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

_BLOCK = 256


def _as_2d(a: Any) -> np.ndarray:
    a = np.asarray(a)
    return a.reshape(-1, 1) if a.ndim == 1 else a


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :] - 2.0 * (a @ b.T)
    return np.maximum(d, 0.0)


def _blocked_rows(a: np.ndarray, b: np.ndarray, fn) -> np.ndarray:
    out = np.empty((len(a), len(b)), dtype=float)
    for start in range(0, len(a), _BLOCK):
        out[start:start + _BLOCK] = fn(a[start:start + _BLOCK, None, :], b[None, :, :])
    return out


class Kernel:
    """Callable Gram-matrix builder; subclasses must be positive semi-definite."""

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def mean_cross(self, a: np.ndarray, b: np.ndarray, block_size: int = 512) -> np.ndarray:
        """Return ``mean_j k(a_i, b_j)`` without storing the full ``(n_a, n_b)`` matrix."""
        a, b = _as_2d(a), _as_2d(b)
        total = np.zeros(len(a), dtype=float)
        for start in range(0, len(b), block_size):
            total += self(a, b[start:start + block_size]).sum(axis=1)
        return total / len(b)


class RBF(Kernel):
    def __init__(self, bandwidth: float = 1.0) -> None:
        self.bandwidth = _positive(bandwidth, "bandwidth")

    def __call__(self, a, b):
        return np.exp(-_sq_dists(_as_2d(a), _as_2d(b)) / (2.0 * self.bandwidth ** 2))


class Laplacian(Kernel):
    """``exp(-||a - b||_1 / bandwidth)``."""

    def __init__(self, bandwidth: float = 1.0) -> None:
        self.bandwidth = _positive(bandwidth, "bandwidth")

    def __call__(self, a, b):
        l1 = _blocked_rows(_as_2d(a), _as_2d(b), lambda x, y: np.abs(x - y).sum(axis=-1))
        return np.exp(-l1 / self.bandwidth)


class Matern(Kernel):
    def __init__(self, nu: float = 1.5, bandwidth: float = 1.0) -> None:
        if nu not in (1.5, 2.5):
            raise ValueError(f"Matern nu must be 1.5 or 2.5, got {nu}.")
        self.nu = nu
        self.bandwidth = _positive(bandwidth, "bandwidth")

    def __call__(self, a, b):
        d = np.sqrt(_sq_dists(_as_2d(a), _as_2d(b))) / self.bandwidth
        if self.nu == 1.5:
            s = math.sqrt(3.0) * d
            return (1.0 + s) * np.exp(-s)
        s = math.sqrt(5.0) * d
        return (1.0 + s + s ** 2 / 3.0) * np.exp(-s)


class Linear(Kernel):
    def __call__(self, a, b):
        return _as_2d(a) @ _as_2d(b).T


class Polynomial(Kernel):
    """``(scale * <a, b> + coef0) ** degree`` with integer degree and ``coef0 >= 0``."""

    def __init__(self, degree: int = 2, coef0: float = 1.0, scale: float = 1.0) -> None:
        if int(degree) != degree or degree < 1:
            raise ValueError(f"degree must be a positive integer, got {degree}.")
        if coef0 < 0 or scale <= 0:
            raise ValueError("Polynomial kernel needs coef0 >= 0 and scale > 0.")
        self.degree, self.coef0, self.scale = int(degree), float(coef0), float(scale)

    def __call__(self, a, b):
        return (self.scale * (_as_2d(a) @ _as_2d(b).T) + self.coef0) ** self.degree


class Delta(Kernel):
    """Indicator of equal rows; for discrete labels."""

    def __call__(self, a, b):
        return _blocked_rows(_as_2d(a), _as_2d(b), lambda x, y: np.all(x == y, axis=-1)).astype(float)


class Constant(Kernel):
    def __init__(self, value: float = 1.0) -> None:
        if value < 0:
            raise ValueError("Constant kernel value must be non-negative.")
        self.value = float(value)

    def __call__(self, a, b):
        return np.full((len(_as_2d(a)), len(_as_2d(b))), self.value)


class _Composite(Kernel):
    def __init__(self, terms: Sequence[Tuple[float, Kernel]]) -> None:
        if not terms:
            raise ValueError("A composite kernel needs at least one term.")
        if any(weight < 0 for weight, _ in terms):
            raise ValueError("Composite kernel weights must be non-negative.")
        self.terms: List[Tuple[float, Kernel]] = [(float(w), k) for w, k in terms]


class Sum(_Composite):
    def __call__(self, a, b):
        return sum(weight * kernel(a, b) for weight, kernel in self.terms)


class Product(_Composite):
    """``(prod_i w_i) * prod_i k_i`` (Schur product of PSD matrices)."""

    def __call__(self, a, b):
        scale = float(np.prod([weight for weight, _ in self.terms]))
        out = None
        for _, kernel in self.terms:
            gram = kernel(a, b)
            out = gram if out is None else out * gram
        return scale * out


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value}.")
    return value


KernelSpec = Union[str, Mapping[str, Any], Kernel]
_NAMES = (
    "rbf", "laplacian", "linear", "polynomial", "matern15", "matern25", "delta", "constant",
)
_ALIASES = {"matern1.5": "matern15", "matern2.5": "matern25", "matern_1.5": "matern15", "matern_2.5": "matern25"}


def make_kernel(
    spec: KernelSpec,
    bandwidth: float = 1.0,
    degree: int = 2,
    coef0: float = 1.0,
) -> Kernel:
    """Build a kernel from a name, a ``Kernel`` or a composition mapping.

    Compositions look like ``{"sum": [(0.5, "rbf"), (0.5, "linear")]}`` or
    ``{"product": [(1.0, "rbf"), (1.0, "delta")]}``; ``bandwidth`` is shared by
    all bandwidth-based leaves.
    """
    if isinstance(spec, Kernel):
        return spec
    if isinstance(spec, Mapping):
        if len(spec) != 1:
            raise ValueError("A composite kernel spec must have exactly one key: 'sum' or 'product'.")
        (kind, items), = spec.items()
        terms = [(weight, make_kernel(sub, bandwidth, degree, coef0)) for weight, sub in items]
        if kind == "sum":
            return Sum(terms)
        if kind == "product":
            return Product(terms)
        raise ValueError(f"Unknown composition '{kind}'. Expected 'sum' or 'product'.")
    name = _ALIASES.get(str(spec).lower(), str(spec).lower())
    if name == "rbf":
        return RBF(bandwidth)
    if name == "laplacian":
        return Laplacian(bandwidth)
    if name == "matern15":
        return Matern(1.5, bandwidth)
    if name == "matern25":
        return Matern(2.5, bandwidth)
    if name == "linear":
        return Linear()
    if name == "polynomial":
        return Polynomial(degree, coef0)
    if name == "delta":
        return Delta()
    if name == "constant":
        return Constant()
    raise ValueError(f"Unknown kernel '{spec}'. Expected one of {list(_NAMES)} or a composition.")


def resolve_bandwidth(
    rule: Union[str, float],
    data: np.ndarray,
    max_points: int = 2000,
    seed: int = 0,
) -> float:
    """Return the RBF-style bandwidth ``h`` for ``rule`` on ``data (n, d)``.

    * ``"median_heuristic"``: ``h`` is the median pairwise Euclidean distance.
    * ``"reference_kmm"``: ``h**2 = median(pairwise squared distances) / log(n)``,
      i.e. the kernel is ``exp(-d**2 / (2 * h**2))``.
    * a number is used as-is.

    The median is computed on at most ``max_points`` rows (seeded subsample).
    Degenerate data (zero median) falls back to ``h = 1``.
    """
    if not isinstance(rule, str):
        return _positive(rule, "bandwidth")
    data = _as_2d(np.asarray(data, dtype=float))
    n = len(data)
    if n < 2:
        return 1.0
    if n > max_points:
        index = np.random.default_rng(seed).choice(n, size=max_points, replace=False)
        data = data[np.sort(index)]
    sq = _sq_dists(data, data)
    if rule == "median_heuristic":
        off_diagonal = sq[~np.eye(len(data), dtype=bool)]
        value = math.sqrt(float(np.median(off_diagonal)))
    elif rule == "reference_kmm":
        value = math.sqrt(float(np.median(sq)) / math.log(max(n, 2)))
    else:
        raise ValueError(
            f"Unknown bandwidth rule '{rule}'. Expected 'median_heuristic', 'reference_kmm' or a number."
        )
    return value if math.isfinite(value) and value > 0 else 1.0
