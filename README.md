# ANN-HPDC-AlSi

Core code of the paper *"Multi-physics guided design and validation of a high-Si die-cast engineering Al alloy with superior strength-ductility, fluidity, and bendability"*.

This repository contains the machine learning (artificial neural network, ANN) modeling workflow for high-pressure die-casting (HPDC) Al-Si alloys. An ANN is trained on a literature dataset to predict the tensile properties (UTS, YS, EL) from alloy composition, interpreted with SHAP analysis, and combined with a grid-mesh composition search and Pareto-frontier selection for alloy design.

## Repository structure

```
ANN-HPDC-AlSi/
├── 1_train.py                     # ANN training script (PyTorch): composition -> UTS / YS / EL
├── 2_shap.py                      # SHAP interpretability analysis of the trained ANN
├── mesh.py                        # Grid-mesh generation of the composition space
├── dataset_train_20260721.csv     # Literature dataset (composition & tensile properties)
├── mesh_data.csv                  # Composition ranges for mesh generation
├── models/                        # Trained model (model.pth), scaler, loss curves and results
├── prediction/                    # Prediction plots (UTS-EL, YS-EL, parallel coordinates)
├── selection/                     # Pareto-frontier selection (input / output)
└── shap_analysis/                 # SHAP plots and feature-importance data
```

## Requirements

- Python 3.8+
- PyTorch, pandas, numpy, scikit-learn, matplotlib, plotly, shap, joblib

```bash
pip install torch pandas numpy scikit-learn matplotlib plotly shap joblib
```

## Usage

1. **Train the ANN model** (saves the model, scaler and training results to `models/`):
   ```bash
   python 1_train.py
   ```
2. **SHAP analysis** of the trained model (saves results to `shap_analysis/`):
   ```bash
   python 2_shap.py
   ```
3. **Composition mesh generation & prediction** (`mesh.py` / `mesh_data.csv`), followed by Pareto selection (see `selection/`).
