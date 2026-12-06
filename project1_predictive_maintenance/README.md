# Project 1: Predictive Maintenance

## 1a. Machine-failure prediction: `01_ai4i_failure_prediction.ipynb`
**Data:** [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI), 10,000 records, 3.4% failures. Save it as `data/ai4i2020.csv`.

- Data-quality checks; found label inconsistencies; removed failure-mode columns to prevent **target leakage**.
- Physics features (power = torque × ω, process−air temperature gap, wear × torque strain) raised CV PR-AUC from **0.73 to 0.87** (ablation).
- Stratified 5-fold CV across a baseline, Logistic Regression, Random Forest and XGBoost; ROC and precision-recall curves.
- **Cost-based alert threshold**: assumed costs for a missed failure, a false alarm and an early catch. Test results with bootstrap confidence intervals.
- SHAP: the model independently recovered the heat-dissipation failure rule.
- MLflow: versioned feature snapshot (content hash), experiment tracking, a reproducibility check, and a registered model (`champion` alias, skops serialisation).
- *Caveat (stated in the notebook):* the dataset is synthetic and generated from simple rules, so three of the failure modes are easy.

## 1b. Turbofan Remaining Useful Life: `02_cmapss_rul.ipynb`
**Data:** [NASA C-MAPSS](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) (FD001). Extract the files into `data/cmapss/`.

- Sensor selection by variance and distinct values (a std-only rule would drop informative sensors); RUL target capped at 125.
- **57 causal rolling features** (mean, std, slope) with a test proving no look-ahead.
- **Feast feature store**: offline Parquet store, online SQLite store, unique entity keys (fixes a train/test ID collision), point-in-time training set verified against direct computation.
- **GroupKFold by engine**. A random row split overstates accuracy (RMSE 9.5 vs 13.7).
- LightGBM, test **RMSE 15.1 cycles** (4.6 when RUL ≤ 25). A "fails within 30 cycles" alert classifier tuned for recall caught **25/25** failing engines.
- MLflow tracking and registry (native LightGBM format) and a **FastAPI service** (`serve/app.py`) that reads features from the online store:
  ```bash
  python -m uvicorn serve.app:app --port 8000     # run from this folder after the notebook; open http://127.0.0.1:8000/docs
  ```
