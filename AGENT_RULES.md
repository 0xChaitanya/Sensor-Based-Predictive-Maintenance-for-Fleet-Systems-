# Agent Rules — Fleet Maintenance ML Project

Follow these rules strictly for **every task** in this repository:

## Allowed Libraries & Models
- **Only use:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `imbalanced-learn`, `xgboost`, `lightgbm`, `catboost`, `matplotlib`, `seaborn`.
- **Never use** PyTorch, TensorFlow, Keras, JAX, AutoML, or pre-trained models.
- **Never use** an LLM to generate predictions or labels.

## Data & Feature Leakage Prevention
- **Never use** `failure`, `followup_days`, or `repair_cost` as features (test data has none).

## Evaluation & Validation
- **Always use** `src/metrics.py` for cost calculation and `folds.csv` for cross-validation (CV) splits.
- **Never tune** on the public leaderboard.

## Experiment Tracking & Reproducibility
- **Log every experiment** in `reports/experiments.md`.
- **Set random seeds** for all stochastic operations, models, and splits.
- **Save out-of-fold (OOF) predictions** as CSV with columns `id, value`.
