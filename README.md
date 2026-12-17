# AeroOps Intelligence

Airline Operational Intelligence, Predictive Analytics, and Mathematical Optimization Platform built on **1,356,814 operated US DOT BTS flights (Q1 2015)**.

## Key Results
- **Delay Propagation:** Consecutive-leg association across `1,015,860` linked legs ($r = 0.6013$, $p < 0.0001$); late inbound ($\ge 15$m) averages **44.15 min** next-leg departure delay vs **3.09 min** on-time.
- **Predictive ML (Chronological Mar Test):** Near-Departure XGBoost + Isotonic Calibration achieves **0.7904 ROC-AUC**, **0.6042 PR-AUC**, and **0.1149 Brier Score**.
- **Operations Research (100-Scenario MILP Benchmark):** `100%` feasibility, **79.04 min** mean delay reduction (`10.7 ms` mean runtime).

## Quickstart
```powershell
.venv\Scripts\uvicorn.exe app.main:app --reload
```
Open `http://127.0.0.1:8000` in your browser.
