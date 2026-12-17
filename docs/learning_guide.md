# AeroOps Intelligence — Project Learning Guide

## 1. Data Engineering (`src/data_pipeline.py`)
- **Why Parquet?** Columnar storage compresses 592 MB CSVs and reads 10x faster.
- **Midnight `2400` Fix:** US DOT encodes midnight as `2400`. Replacing `2400` with `0000` on the *same* date puts flights 24 hours early; we advance `+1 day`.

## 2. Analytical SQL (`sql/02_analytical_queries.sql`)
- **CTEs (`WITH ...`):** Break complex queries into readable stages.
- **`LAG() OVER (PARTITION BY TAIL_NUMBER, MONTH, DAY ORDER BY SCHEDULED_DEP_DT)`:** Links each flight to the previous leg operated by the exact same aircraft on that day.

## 3. Statistics & ML (`src/eda_v2.py`, `src/train_ml_v2.py`)
- **Correlation $\neq$ Causation:** $r = 0.6013$ shows strong association between consecutive legs, but shared airport weather/ATC congestion can confound both.
- **Chronological Split:** Never use random `train_test_split` on time-series operations. Train on Jan–Feb 21, calibrate on Feb 22–28, test on March.
- **Isotonic Calibration:** Maps raw tree scores to true empirical probabilities, lowering Brier score.

## 4. Operations Research (`src/optimizer_v2.py`)
- **Decision Variables:** $x_{i,j} \in \{0, 1\}$ (1 if aircraft $i$ flies flight $j$).
- **Constraints:** $\sum_i x_{i,j} = 1$ (every flight covered) and $\sum_j x_{i,j} \le 1$ (aircraft flies at most 1 outbound leg).
- **Objective:** Minimize $\sum_{i,j} (\text{delay}_{i,j} \cdot c_{\text{delay}} \cdot w_j + \text{swap}_{i,j} \cdot c_{\text{swap}}) x_{i,j}$.
