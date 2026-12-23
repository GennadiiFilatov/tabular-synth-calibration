# tabular-synth-calibration

A research framework for **calibrating synthetic tabular data quality** so that model-selection rankings on synthetic data faithfully reflect rankings on real holdout data. The core contribution is **BPR Calibration** (Bayesian Personalized Ranking), a rank-preserving correction layer that wraps any generative model and significantly improves models' rank preservation between synthetic and real model-evaluation losses.

---

## Motivation

Synthetic tabular data is increasingly used as a cheap proxy for real data in model selection and hyperparameter search. However, the *relative ordering* of models by loss on synthetic data is often poorly correlated with the ordering on real data. This project formalises the calibration problem and proposes methods to close that gap without requiring access to a large real test set.

---

## Methods

| Method | Class | Description |
|---|---|---|
| **BPR** | `SyntheticBPRCalibrator` | Pairwise ranking loss with temperature, margin penalty (β), and L2 regularisation (λ). Primary contribution. |
| **Standard** | `SyntheticCalibrator` | Linear/ridge correction baseline. |
| **Density** | `SyntheticDensityCalibration` | XGBoost-based density-ratio re-weighting. |
| **PPI** | `PPICalibration` | Prediction-powered inference calibration. |

All methods share a common k-fold evaluation harness that trains calibrators on a held-out calibration split, then measures Spearman rank correlation on a disjoint test set.

---

## Generative Backends

Five pretrained generative models are supported and pre-trained checkpoints are stored under `notebooks/gan_models/`:

- **CTGAN** — Conditional GAN for tabular data (`sdv` / `ctgan`)
- **TVAE** — Variational autoencoder for tabular data (`sdv`)
- **TabDDPM** — Denoising diffusion model for tabular data (`synthcity`)
- **TabPFGen** — Prior-data fitted network generative model (`tabpfgen`)
- **Gaussian Copula** — Parametric copula baseline (`sdv`)

Each checkpoint is keyed as `{dataset}_{method}_{timestamp}/`.

---

## Datasets

Ten benchmark datasets are used by default, covering both classification and regression:

| Dataset | Task |
|---|---|
| `heart_disease` | Classification |
| `diabetes` | Classification |
| `german_credit` | Classification |
| `mushroom` | Classification |
| `obesity` | Classification |
| `wine_quality` | Regression |
| `abalone` | Regression |
| `california_housing` | Regression |
| `concrete_strength` | Regression |
| `diabetes_regression` | Regression |

Datasets are loaded automatically via `ucimlrepo` on first run.

---

## Project Structure

```
tabular-synth-calibration/
├── src/synth_validation/
│   ├── runner.py          # ExperimentRunner — main entry point
│   ├── calibrator.py      # BPR, Standard, Density, PPI calibrators
│   ├── generation.py      # SyntheticDataGenerator (CTGAN / TVAE / TabDDPM)
│   ├── models.py          # Model pool + ModelSelector
│   ├── metrics.py         # Spearman, NDCG, hit-rate, rank preservation
│   ├── confidence.py      # CI estimation and aggregation
│   ├── data_loader.py     # UCI dataset loading and preprocessing
│   ├── shap_analizer.py   # SHAP-based feature importance
│   ├── theory.py          # Theoretical bounds and guarantees
│   ├── family_composition.py  # Model-family dependence of calibration (WP1)
│   └── utils.py           # Shared utilities
├── notebooks/
│   ├── gan_models/        # Pretrained generative model checkpoints
│   ├── family_dependency_experiment.ipynb  # Family-composition & M_calibration-sweep experiments
│   └── *.ipynb            # Experiment notebooks (Parts 1–3)
├── tests/
│   └── test_family_composition.py
└── requirements.txt
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Quick Start

```python
from src.synth_validation.runner import ExperimentRunner

runner = ExperimentRunner(
    dataset_name="heart_disease",
    synth_method="ctgan",          # "ctgan" | "tvae" | "tabddpm" | "tabpfgen" | "gaussian_copula"
    task_type="classification",
    gan_model_dir="notebooks/gan_models",
)

results_standard = runner.run_kfold_calibration_experiment(
    n_folds=5,
    M_calibration=15,
    synth_size_multiplier=1.0,
    calib_test_ratio=0.2,
)

results_bpr = runner.run_kfold_bpr_calibration_experiment(
    n_folds=5,
    M_calibration=15,
    synth_size_multiplier=1.0,
    calib_test_ratio=0.2,
)
```

---

## Key Hyperparameters (BPR)

| Parameter | Default | Effect |
|---|---|---|
| `bpr_tau` | 0.1 | Score distribution temperature — keep ≤ 1.0 for regression |
| `bpr_beta` | 10.0 | Pairwise margin penalty — values < 1 harm regression |
| `bpr_lambda_reg` | 0.8 | L2 regularisation — higher is better for BPR |
| `M_calibration` | 50 | Calibration-pool size; configurable per experiment |

---

## Experiments

Each task builds disjoint `U_eval` and `U_cal` architecture universes with 100 configurations each (25 per family). Experiments select a fixed-size `H_eval` of 50 architectures from `U_eval` and a configurable `H_cal` from `U_cal`; pools are checked by stable architecture ID before training. Pool IDs, regimes, and seeds are stored in fold results.

`src/synth_validation/family_composition.py` measures how the **model-family composition** and **size** of `H_cal` affect calibration quality. It exposes two functions built on top of `ExperimentRunner`:

- `run_family_composition_experiment` — supports `random_mixed`, `LOFO_cal(f)`, and `LOFO_eval(f)` with fixed evaluator pools and metrics split by seen versus held-out families. Explicit single-family compositions remain available when their U_cal capacity supports `M_calibration`.
- `run_mcal_sweep_experiment` — fixes the family composition of `H_cal` (default: all families) and sweeps the calibration pool size `M_calibration`.

The loss-sort experiment preserves its candidate-ranking procedure within `U_cal`; that method intentionally scores unselected U_cal candidates before choosing `H_cal`. Other experiments train only the selected H_eval and H_cal architectures.

Available experiment notebooks:
- `notebooks/family_dependency_group1_regression.ipynb` — Regression datasets (`concrete_strength`, `california_housing`, `abalone`, `diabetes_regression`)
- `notebooks/family_dependency_group2_classification_a.ipynb` — Classification group A (`diabetes`, `german_credit`, `heart_disease`)
- `notebooks/family_dependency_group3_classification_b.ipynb` — Classification group B (`mushroom`, `obesity`, `wine_quality`)
- `notebooks/family_dependency_experiment.ipynb` — Single-dataset demo (`concrete_strength` / CTGAN)

## Loss-space KMM

- Run `pytest tests/test_kmm_loss.py tests/test_kmm_alignment.py` for focused checks.
- Open `experiments/kmm_loss_space.ipynb` in Colab and run all cells (FAST mode is enabled by default).
- The notebook generates shifted synthetic classification data and caches fitted models/loss matrices in `cache/`.
- CSV results are written to `results/`; plots are written to `figures/`.
- Set `FAST=False, FULL=True` in the notebook config cell to enable larger sweeps and ablations.

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{filatov2026when,
  title={When Synthetic Data Is Enough: Calibration for Tabular Model Ranking},
  author={Gennadii Filatov and Irina Deeva},
  booktitle={Towards Trustworthy Predictions: Theory and Applications of Calibration for Modern AI},
  year={2026},
  url={https://openreview.net/forum?id=YECegW8nBY}
}
```
