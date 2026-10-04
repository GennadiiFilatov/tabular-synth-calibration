import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synth_validation.calibrator import SyntheticDataCalibrator
from synth_validation.runner import ExperimentRunner


class _ZeroRegressor:
    @staticmethod
    def predict(X):
        return np.zeros(len(X), dtype=float)


def test_alignment_and_constrained_alias_produce_identical_weights(monkeypatch):
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner._calibrator_registry = {}
    runner.calibrator = SyntheticDataCalibrator(
        lambda_reg=0.1,
        verbose=False,
        task_type="regression",
        loss_type="mse",
    )

    constrained_only = runner._init_calibration_registry(["constrained"])
    assert "constrained" in constrained_only
    assert constrained_only["constrained"] is runner.calibrator

    runner._calibrator_registry = {}
    registry = runner._init_calibration_registry(["alignment", "constrained"])
    assert "alignment" in registry
    assert "constrained" in registry
    assert registry["alignment"] is runner.calibrator
    assert registry["constrained"] is runner.calibrator

    fit_arguments = {
        "calibration_models": [_ZeroRegressor()],
        "X_synth": pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]}),
        "y_synth": pd.Series([0.0, 1.0, 2.0, 3.0]),
        "X_real_val": pd.DataFrame({"x": [4.0, 5.0]}),
        "y_real_val": pd.Series([1.0, 2.0]),
    }

    runner._fit_calibrator_for_method(
        "alignment", registry["alignment"], **fit_arguments
    )
    alignment_weights = registry["alignment"].weights.copy()
    runner._fit_calibrator_for_method(
        "constrained", registry["constrained"], **fit_arguments
    )
    constrained_weights = registry["constrained"].weights.copy()

    np.testing.assert_array_equal(alignment_weights, constrained_weights)
