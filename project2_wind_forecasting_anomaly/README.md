# Project 2: Wind Turbine SCADA, Underperformance Detection & Power Forecasting

**Notebook:** `01_wind_scada_anomaly_forecasting.ipynb`
**Data:** [Wind Turbine SCADA Dataset](https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset) (Kaggle): one turbine, 2018, 10-minute records. Save it as `data/T1.csv`.

## Anomaly detection & KPIs
- Time-grid completeness check: 3.9% of records missing (three 87–104 h outages), mapped and excluded from scoring.
- Three methods compared:
  - a physics rule for downtime (wind in the operating range, power ≈ 0);
  - a **robust power-curve residual** (median/MAD z-score per wind-speed bin) for underperformance and derating;
  - **Isolation Forest**, with an analysis of why it flags *rare* points rather than *lossy* ones.
- 2018 KPIs: 11,013 MWh produced; 457 MWh lost to downtime and 260 MWh to underperformance; **95.4% time-based availability**; 36.3% capacity factor.
- Stoppage events: **MTTR 5.2 h, MTBF 151 h**. The 5 biggest stoppages account for 54% of downtime energy loss.

## Forecasting (24 h ahead, hourly)
- 60-origin **walk-forward backtest** (Nov–Dec 2018): persistence, seasonal naive, SARIMA(2,0,1)(1,0,1)₂₄, Prophet, LightGBM (direct multi-horizon), and an oracle given the actual wind.
- LightGBM: **16% RMSE skill** over persistence. Persistence and SARIMA win at short horizons; Prophet is worse than persistence on this weather-driven signal.
- Metrics: MAE, RMSE, nMAE, **WAPE** and filtered **MAPE**, with a demonstration of why MAPE breaks on near-zero output.
- The oracle (69% skill) shows that weather-forecast (NWP) inputs are the main lever for day-ahead accuracy.
- Pitfall documented: day-of-year features memorised dates when less than a year of history was available.
- All results tracked in MLflow.
