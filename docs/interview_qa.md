# AeroOps Intelligence — Technical Interview Q&A Bank

1. **Q: Why is Model A (Schedule-Only) ROC-AUC 0.6221 while Model B (Near-Departure) is 0.7904?**
   - *A:* Model A strictly excludes post-departure leakage and inbound aircraft status. Schedule features alone cannot foresee sudden weather or ATC shocks. Model B adds `INBOUND_DELAY` and `TURNAROUND_MIN` (available ~1–2 hours pre-departure), which captures cascading propagation.

2. **Q: Why did you use PR-AUC and Brier Score instead of just Accuracy?**
   - *A:* Only 21.12% of flights are delayed $\ge 15$ min. A dummy majority classifier gets 80.4% accuracy with 0% recall. PR-AUC measures precision-recall trade-off on the minority delayed class, and Brier Score measures probability calibration.

3. **Q: Why did you calibrate on Feb 22–28 instead of March?**
   - *A:* Fitting `IsotonicRegression` on the March test set would leak test-set distribution into the model. Keeping March untouched guarantees an unbiased final evaluation.

4. **Q: What happens in your MILP if `n_aircraft < n_flights`?**
   - *A:* The equality constraint $\sum_i x_{i,j} = 1$ becomes infeasible—which is why real-world airline recovery either allows flight cancellations (with a high penalty) or requires standby aircraft.

5. **Q: Can you deploy this directly at IndiGo?**
   - *A:* No—this is a research prototype trained on US DOT 2015 data. Deploying at IndiGo would require internal A320neo/A321neo tail-level schedules, crew FDTL rules, and real delay/swap cost parameters.
