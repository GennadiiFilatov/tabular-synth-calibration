"""
Synthetic Data Validation Package.

A framework for validating machine learning models using synthetic data
with calibration techniques to improve rank preservation.
"""

from .utils import RANDOM_SEED, CV_RANDOM_STATE, setup_random_seeds
from .data_loader import DataLoader
from .generation import SyntheticDataGenerator, plot_sdv_training_loss
from .models import ModelSelectionFramework, ModelConfig
from .metrics import EvaluationMetrics
from .confidence import ConfidenceIntervalEstimator
from .runner import ExperimentRunner
from .calibrator import (
    KMMAlignmentCalibrator,
    KMMAlignmentConfig,
    SyntheticBPRCalibrator,
    SyntheticDataCalibrator,
    SyntheticKMMCalibration,
    build_kernel_terms,
    centering_matrix,
    prepare_data,
    solve_kmm_alignment,
)
from .shap_analizer import SHAPWeightsAnalyzer
from .family_composition import run_family_composition_experiment, run_mcal_sweep_experiment
from .pooling import PoolConfig, assert_disjoint_pools, assert_disjoint_universes, build_pools
from .experiment_artifacts import write_experiment_artifacts

# Try importing optional modules
try:
    from .theory import TheoreticalFramework
except ImportError:
    TheoreticalFramework = None

__all__ = [
    # Core classes
    'ExperimentRunner',
    'DataLoader',
    'SyntheticDataGenerator',
    'ModelSelectionFramework',
    'ModelConfig',
    'SyntheticDataCalibrator',
    'KMMAlignmentCalibrator',
    'KMMAlignmentConfig',
    'DualSHAPAnalyzer',
    'EvaluationMetrics',
    'ConfidenceIntervalEstimator',
    'TheoreticalFramework',
    'run_family_composition_experiment',
    'run_mcal_sweep_experiment',
    'PoolConfig',
    'build_pools',
    'assert_disjoint_pools',
    'assert_disjoint_universes',
    'write_experiment_artifacts',
    
    # Utilities
    'RANDOM_SEED',
    'CV_RANDOM_STATE',
    'setup_random_seeds',
    'plot_sdv_training_loss',
]

__version__ = '0.1.0'
