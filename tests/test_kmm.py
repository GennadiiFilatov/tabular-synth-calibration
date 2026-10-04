#!/usr/bin/env python
"""Unit test for Kernel Mean Matching (KMM) calibration."""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synth_validation.calibrator import SyntheticKMMCalibration


def test_kmm_calibration():
    np.random.seed(42)
    n_real = 50
    n_synth = 100

    X_real = np.random.randn(n_real, 3)
    X_synth = np.random.randn(n_synth, 3) + 1.0

    real_df = pd.DataFrame(X_real, columns=["f0", "f1", "f2"])
    synth_df = pd.DataFrame(X_synth, columns=["f0", "f1", "f2"])

    kmm = SyntheticKMMCalibration(task_type="regression", loss_type="mse", verbose=False)
    weights = kmm.fit(real_df, synth_df)

    assert weights.shape == (n_synth,)
    assert np.all(weights >= 0.0)
    assert abs(weights.sum() - 1.0) < 1e-5
    assert np.all(weights <= kmm.B)


if __name__ == "__main__":
    test_kmm_calibration()
    print("test_kmm_calibration passed.")
