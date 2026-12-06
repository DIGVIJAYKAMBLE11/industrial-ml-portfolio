# Industrial ML Portfolio: Predictive Maintenance, Forecasting, Anomaly Detection & MLOps

Three end-to-end projects on public industrial datasets. Each one covers the full lifecycle: data quality → features → validation designed for the problem → business KPIs → MLOps. Every notebook was **executed top to bottom**; the outputs you see are real results.

| # | Project | Domain | Key techniques | Headline results |
|---|---|---|---|---|
| 1 | [Predictive maintenance](project1_predictive_maintenance/) | Turbofan engines (NASA C-MAPSS), milling machines (AI4I 2020) | Causal rolling features, GroupKFold, LightGBM, cost-based thresholds, SHAP, **Feast feature store**, **MLflow registry**, **FastAPI** | RUL test RMSE 15.1 cycles (4.6 near failure); 30-cycle alert caught 25/25 failing engines; physics features PR-AUC 0.73 → 0.87 |
| 2 | [Wind turbine SCADA](project2_wind_forecasting_anomaly/) | Renewable power | Power-curve anomaly detection (rule, robust z, Isolation Forest), availability/MTBF/MTTR, SARIMA, Prophet, LightGBM, walk-forward backtest | 95.4% availability, 716 MWh lost quantified; LightGBM 16% RMSE skill over persistence |
| 3 | [Gas turbine emissions (PEMS)](project3_gas_turbine_emissions/) | Fossil power / emissions | SQL (DuckDB), Ridge/RF/LightGBM/**PyTorch MLP**, PSI/KS drift, calibrated drift alarm, retraining policies, LLM summary with fact-checking | Diagnosed concept drift; drift-triggered retraining cut MAE 11.0 → 6.3 with 17 vs 31 retrains |

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate        # Windows (use source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # project 3 only
```
Then download each dataset into the project's `data/` folder (links in each project README) and run the notebooks from inside that project folder.

## What these projects emphasise
- **Honest validation:** leakage checks, splits by engine or by time, walk-forward backtests, test sets used once, bootstrap confidence intervals.
- **Physics and domain knowledge as features:** power, temperature drop, strain, pressure ratio; failure modes translated into features and validation criteria.
- **Operational KPIs:** cost of missed failures vs false alarms, availability, capacity factor, lost MWh, MTBF/MTTR, emissions exceedances.
- **MLOps:** experiment tracking, model registry with aliases, feature store with point-in-time joins, an API that serves features from the online store, drift monitoring and retraining policies.
- **Documented pitfalls:** each notebook records real issues found during the work (e.g. calendar features memorising dates, an uncalibrated PSI threshold firing every month, an MLflow signature catching a dtype mismatch) and how each was fixed.
