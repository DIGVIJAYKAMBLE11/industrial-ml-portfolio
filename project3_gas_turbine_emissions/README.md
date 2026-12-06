# Project 3: Gas Turbine NOx/CO, Predictive Emissions Monitoring (PEMS) with Drift Detection

**Notebook:** `01_gas_turbine_pems_drift.ipynb`
**Data:** [Gas Turbine CO and NOx Emission Data Set](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set) (UCI): 36,733 hourly records, 2011–2015. Put `gt_2011.csv` … `gt_2015.csv` in `data/`.

- **SQL (DuckDB):** null, duplicate and physical-range checks per year, yearly profiles, and window-function features (temperature drop, pressure ratio, 24 h rolling ambient temperature). Target lags excluded, because a PEMS must run without the analyser.
- **Models:** Ridge, Random Forest, LightGBM and a **PyTorch MLP** with early stopping. Time-ordered protocol: select on 2013, test once on 2014–2015. CO modelled on a log scale.
- **Concept drift finding:** the flexible models won on 2013 (MAE about 5.3) but reached negative R² on 2014–2015. Average NOx fell from 68.8 to 60.0 mg/m³ with little change in the inputs; Ridge generalised best.
- **Drift monitoring:**
  - PSI and KS per feature and year;
  - seasonal ambient features excluded from alarms;
  - a PSI threshold **calibrated on normal operation** (the textbook 0.25 fired in every normal month).
- **Retraining policies** (static, yearly, performance-triggered, performance + calibrated drift, monthly). Drift-triggered retraining cut 2014–2015 MAE from **11.0 to 6.3** with 17 retrains, vs 31 for monthly retraining.
- **Compliance view:** recall vs false alarms for high-emission hours.
- **GenAI:** an LLM-written stakeholder summary built only from computed facts, with an automatic **number verifier** that blocks hallucinated figures. The Claude API call is opt-in (`USE_LLM = False` by default); a template fallback runs through the same verifier.
