import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synth_validation.kernel_registry import (
    Kernel,
    make_kernel,
    resolve_bandwidth,
)

RNG = np.random.default_rng(0)
X = RNG.normal(size=(30, 3))
LABELS = RNG.integers(0, 3, size=(30, 1))

SPECS = [
    "rbf", "laplacian", "linear", "polynomial", "matern15", "matern25", "constant",
    {"sum": [(0.3, "rbf"), (2.0, "linear")]},
    {"product": [(1.5, "rbf"), (0.5, "laplacian")]},
    {"sum": [(1.0, {"product": [(1.0, "rbf"), (1.0, "polynomial")]}), (0.1, "matern25")]},
]


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_kernels_are_symmetric_and_psd(spec):
    K = make_kernel(spec, bandwidth=1.3)(X, X)
    assert np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() >= -1e-8 * max(1.0, np.abs(K).max())


def test_delta_kernel_is_psd_on_discrete_labels():
    K = make_kernel("delta")(LABELS, LABELS)
    assert set(np.unique(K)) <= {0.0, 1.0}
    assert np.linalg.eigvalsh(K).min() >= -1e-10


def test_negative_weights_and_unknown_names_raise():
    with pytest.raises(ValueError, match="non-negative"):
        make_kernel({"sum": [(-1.0, "rbf")]})
    with pytest.raises(ValueError, match="Unknown kernel"):
        make_kernel("sigmoid")
    with pytest.raises(ValueError, match="composition"):
        make_kernel({"max": [(1.0, "rbf")]})


def test_kernel_instances_pass_through():
    kernel = make_kernel("rbf", 2.0)
    assert isinstance(kernel, Kernel) and make_kernel(kernel) is kernel


@pytest.mark.parametrize("spec", ["rbf", "laplacian", "matern15"])
def test_mean_cross_matches_dense_mean_without_full_matrix(spec):
    kernel = make_kernel(spec, bandwidth=1.1)
    other = RNG.normal(size=(23, 3))
    expected = kernel(X, other).mean(axis=1)
    np.testing.assert_allclose(kernel.mean_cross(X, other, block_size=5), expected, atol=1e-12)


def test_bandwidth_rules():
    data = RNG.normal(size=(40, 2))
    sq = ((data[:, None] - data[None]) ** 2).sum(-1)
    off_diagonal = sq[~np.eye(40, dtype=bool)]

    assert resolve_bandwidth(2.5, data) == 2.5
    assert resolve_bandwidth("median_heuristic", data) == pytest.approx(np.sqrt(np.median(off_diagonal)))
    assert resolve_bandwidth("reference_kmm", data) == pytest.approx(np.sqrt(np.median(sq) / np.log(40)))
    with pytest.raises(ValueError):
        resolve_bandwidth("silverman", data)
    assert resolve_bandwidth("median_heuristic", np.zeros((5, 2))) == 1.0
