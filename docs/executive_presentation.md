# AeroOps Intelligence — Executive Presentation (6 Slides)

## Slide 1: Business Problem
- Low-Cost Carriers (e.g., IndiGo) rely on high aircraft utilization and tight 25–35 min turnarounds.
- An early-morning delay propagates across an aircraft's daily rotation, hurting On-Time Performance (OTP) and increasing operational costs.

## Slide 2: Data & Methodology
- **Dataset:** 1,403,471 Q1 2015 US DOT BTS flights (`1,356,814` operated, `43,501` cancelled preserved).
- **4-Pillar Architecture:** Analytical SQL (Star Schema) -> Statistical EDA -> Leak-Free ML (Chronological Split + Isotonic Calibration) -> MILP Aircraft Recovery.

## Slide 3: Key Operational Findings
- Departure delay rate nearly triples from **9.71%** (05:00 AM) to **27.81%** (06:00 PM).
- **Late Aircraft Delay** accounts for **39.35%** of all delay minutes.
- Consecutive-leg association across **1,015,860** linked legs: Pearson $r = 0.6013$ ($p < 0.0001$); late inbound ($\ge 15$m) averages **44.15 min** next-leg departure delay vs **3.09 min** on-time.

## Slide 4: Predictive ML Performance (March Test Set)
- **Model A (Schedule-Only XGBoost):** `0.6221` ROC-AUC, `0.2649` PR-AUC, `0.1571` Brier.
- **Model B (Near-Departure XGBoost + Isotonic Calibration):** `0.7904` ROC-AUC, `0.6042` PR-AUC, `0.1149` Brier (vs Majority Baseline `0.1923` Brier).

## Slide 5: Prescriptive OR Optimization (100-Scenario Benchmark)
- **MILP Formulation:** Binary aircraft-to-flight assignment minimizing weighted delay cost + swap penalty.
- **Results:** `100%` feasibility (`10.7 ms` mean runtime), **79.04 min** mean delay reduction (`67.61 min` median), **$8,141.52** mean simulated net savings.

## Slide 6: Recommendations & Limitations
- **Recommendations:** Deploy near-departure risk scoring for hub dispatchers; prioritize aircraft swaps on high-priority/high-downstream-impact flights.
- **Limitations:** US BTS 2015 data (not validated on IndiGo internal data); simulated OR costs; crew FDTL constraints not modeled.
