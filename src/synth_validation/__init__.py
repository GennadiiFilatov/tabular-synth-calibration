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
    EntropyBalancingCalibrator,
    EntropyBalancingConfig,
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
from .family_composition import (
    plot_pairwise_family_heatmaps,
    run_family_composition_experiment,
    run_pairwise_family_interaction_experiment,
    run_mcal_sweep_experiment,
    run_loss_kmm_mcal_sweep_experiment,
    summarize_pairwise_family_interactions,
)
from .pooling import PoolConfig, assert_disjoint_pools, assert_disjoint_universes, build_pools
from .experiment_artifacts import build_result_id, load_completed_result_ids, write_experiment_artifacts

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
    'EntropyBalancingCalibrator',
    'EntropyBalancingConfig',
    'KMMAlignmentCalibrator',
    'KMMAlignmentConfig',
    'SHAPWeightsAnalyzer',
    'EvaluationMetrics',
    'ConfidenceIntervalEstimator',
    'TheoreticalFramework',
    'run_family_composition_experiment',
    'run_mcal_sweep_experiment',
    'run_loss_kmm_mcal_sweep_experiment',
    'run_pairwise_family_interaction_experiment',
    'summarize_pairwise_family_interactions',
    'plot_pairwise_family_heatmaps',
    'PoolConfig',
    'build_pools',
    'assert_disjoint_pools',
    'assert_disjoint_universes',
    'write_experiment_artifacts',
    'load_completed_result_ids',
    'build_result_id',
    
    # Utilities
    'RANDOM_SEED',
    'CV_RANDOM_STATE',
    'setup_random_seeds',
    'plot_sdv_training_loss',
]

__version__ = '0.1.0'
