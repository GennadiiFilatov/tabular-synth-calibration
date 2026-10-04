import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synth_validation.family_composition import run_family_composition_experiment


class _RunnerStub:
    model_selector = SimpleNamespace(
        FAMILIES=(),
        get_model_architectures=lambda: [],
    )
    pool_config = SimpleNamespace(M_calibration=1)

    @staticmethod
    def _get_architecture_universes():
        return [], []

    @staticmethod
    def _build_model_pools(*args, **kwargs):
        return [], [], {}


def test_constrained_passes_family_method_validation():
    with pytest.warns(UserWarning, match="No valid regimes"):
        result = run_family_composition_experiment(
            _RunnerStub(), compositions={}, calibration_method="constrained"
        )
    assert result.empty
