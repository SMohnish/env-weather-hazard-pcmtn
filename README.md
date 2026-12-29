# Physics-Constrained Environmental & Weather Hazard Prediction (PC-MTN v2)

Physics-Constrained Multi-Task Network (`PCMTNv2`) for multi-label environmental hazard prediction from multivariate sensor time-series and static geography features.

## Overview

- **Hazards (7):** `flood`, `fire`, `aqi`, `heat`, `landslide`, `leak`, `waterquality`
- **Sensor inputs (12 channels, 72 steps @ 10 min = 12 h):** `temp_c`, `rh_pct`, `rain_mm`, `water_level_m`, `soil_moisture_pct`, `pm25_ug_m3`, `pm10_ug_m3`, `co_ppm`, `no2_ppm`, `so2_ppm`, `wind_speed_ms`, `vibration_rms_g`
- **Geography inputs (18 features):** `slope_deg`, `slope_aspect_sin`, `slope_aspect_cos`, `elevation_m`, `catchment_area_ha`, soil one-hot (`clay`, `loam`, `sandy`, `silt`, `peat`), vegetation one-hot (`forest`, `shrub`, `agricultural`, `bare`, `urban`), and terrain one-hot (`concave`, `convex`, `planar`)
- **Physics regularization:** Governing physics priors (`physics_prior_scores`) act only as a soft training-time penalty (`physics_penalty_loss`) alongside `focal_loss`, with no hard override at inference.

## Repository Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── model.py              # PCMTNv2 (TCN + TemporalAttention + GeoEncoder), losses, MC-dropout
│   ├── train.py              # Regularized training pipeline (SMOTE, early stopping, evaluation)
│   └── generate_dataset.py   # Synthetic multi-hazard time-series + geography dataset generator
├── results/                  # Evaluation metrics, scalers, and training/test plots
├── data/                     # Generated .npy dataset splits (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup & Usage

Install dependencies (ensure `physicsnemo` is available in your Python or NVIDIA PhysicsNeMo environment):

```bash
pip install -r requirements.txt
```

1. **Generate the synthetic dataset** (outputs to `./data/sequences/`):

```bash
python -m src.generate_dataset
```

2. **Train and evaluate `PCMTNv2`** (outputs to `./results/`):

```bash
python -m src.train
```

3. **Run model sanity check** (forward pass, loss gradients, checkpoint round-trip, ONNX export):

```bash
python -m src.model
```

## Results

Trained with `tcn_levels=4`, `tcn_hidden=64`, `head_dropout=0.35`, `weight_decay=5e-4`, `lambda_phys=0.15`, and training-only SMOTE (`ratio=0.6` on `heat`, `fire`, `flood`, `leak`). Best checkpoint selected by early stopping at **epoch 16** (`val_loss = 0.0775`, **192,942 parameters**, **3,076 test samples**).

### Test Metrics

| Hazard | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `flood` | 0.9620 | 0.7018 | 0.8621 | 0.7737 | 0.9829 |
| `fire` | 0.9327 | 0.7230 | 0.7092 | 0.7160 | 0.9325 |
| `aqi` | 0.9184 | 0.7789 | 0.8328 | 0.8050 | 0.9625 |
| `heat` | 0.9210 | 0.6388 | 0.5316 | 0.5803 | 0.8911 |
| `landslide` | 0.9444 | 0.8499 | 0.9284 | 0.8874 | 0.9866 |
| `leak` | 0.9295 | 0.6898 | 0.8387 | 0.7570 | 0.9588 |
| `waterquality` | 0.9204 | 0.8854 | 0.8687 | 0.8769 | 0.9747 |
| **Mean** | **0.9326** | **0.7525** | **0.7959** | **0.7709** | **0.9556** |

### Evaluation & Training Plots

#### Per-Hazard Test Performance
![Per-Hazard Test Metrics](results/metrics_bar.png)

#### ROC Curves
![ROC Curves](results/roc_curves.png)

#### Confusion Matrices
![Confusion Matrices](results/confusion_matrices.png)

#### Training Progress
![Training and Validation Loss](results/loss_curve.png)

#### Loss Components (Focal Loss vs Physics Penalty)
![Loss Components](results/loss_components.png)
