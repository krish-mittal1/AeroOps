# AeroOps Intelligence — Project Status & Audit Log

## Audit Findings (Initial State)
1. **Data Engineering (Phase A):**
   - `2400` HHMM timestamps were replaced with `0000` on the *same* date instead of advancing to the next day (`+1 day`), causing midnight-crossing flights to appear 24 hours early.
   - Cancelled flights (`43,501`) were dropped before saving `flights_q1_clean.parquet`, losing cancellation analytics.
   - No automated data-quality report or schema validation tests existed.
2. **SQL Warehouse (Phase B):**
   - `sql/` directory was empty. `psql` is not installed locally; we will author full PostgreSQL Star Schema DDL + analytical SQL queries and cross-validate them locally using DuckDB.
3. **Statistical Analysis & EDA (Phase C):**
   - Hourly delay curve (9.71% at 5 AM -> 27.81% at 6 PM) is suggestive but not causal proof of propagation. Need direct consecutive-leg analysis (`prev_arr_delay` vs `next_dep_delay`, turnaround buffer vs propagated delay, correlation + confidence intervals).
4. **Machine Learning V2 (Phase D):**
   - Only Schedule-Only features were used (ROC-AUC 0.6215). Need **Model A (Schedule-Only)** vs **Model B (Near-Departure Operational)** with historical rolling/route/airport/airline rates (strictly leak-free), **Random Forest** added, **probability calibration** (Isotonic/Platt), **reliability diagrams**, and **business-cost threshold selection**.
5. **Rotation Simulation (Phase E):**
   - `N479HA` (14 legs on 2015-03-15) had `673.0 min` simulated delay vs near-zero actual delay—need to audit airport continuity, turnaround intervals, and timezone/overnight handling, and validate across a full day's fleet.
6. **Operations Research V2 (Phase F):**
   - Only 1 toy 3x3 scenario was tested (`80 -> 5 min`). Need a **100-scenario benchmark suite** comparing Original, Greedy Heuristic, and MILP, plus full sensitivity analysis.
7. **BI & Excel (Phases G & H):**
   - Power BI data model, Power Query, DAX measures, and an automated Excel workbook (`reports/AeroOps_Analytics.xlsx`) with formulas, tables, and charts are missing.
8. **Indian Aviation Benchmarking (Phase I):**
   - Missing sourced DGCA/IndiGo benchmarking module.
9. **Testing & Docs (Phases K & L):**
   - Zero `pytest` tests; need full unit, integration, leakage, and API tests plus interview/learning docs.

## Phase Tracker
- [x] Initial Audit
- [ ] Phase A — Data Engineering Upgrade
- [ ] Phase B — PostgreSQL Analytics Warehouse
- [ ] Phase C — Statistical Analysis & EDA V2
- [ ] Phase D — Machine Learning V2 & Calibration
- [ ] Phase E — Rotation Simulation Validation
- [ ] Phase F — OR Optimization V2 & 100-Scenario Benchmark
- [ ] Phase G — Power BI BI Package
- [ ] Phase H — Excel Business Analytics Workbook
- [ ] Phase I — Indian Aviation Benchmarking
- [ ] Phase J — FastAPI Decision-Support Upgrade
- [ ] Phase K — Testing & Reproducibility
- [ ] Phase L — Documentation & Interview Prep
