# Indian Aviation & IndiGo Benchmarking Context

> **Important Provenance Note:** All flight-level ML models, rotation simulations, and OR benchmarks in AeroOps Intelligence are trained and validated on **US DOT BTS Q1 2015** data. Public Indian aviation data (DGCA / MoCA) is published only at an aggregated monthly/airline level without `TAIL_NUMBER` microdata. **No predictive model in this repository is claimed to be validated on IndiGo's internal operational data.**

## Why This Matters for IndiGo (LCC Business Context)
- **Scale & Market Share:** IndiGo is India's largest carrier (~60%+ domestic market share per DGCA monthly traffic reports).
- **LCC Unit Economics:** IndiGo operates a predominantly single-family narrowbody fleet (Airbus A320neo/A321neo) with high daily aircraft utilization and tight turnaround windows (25–35 minutes).
- **Key Industry KPIs (Definitions):**
  - **OTP (On-Time Performance):** % of flights departing/arriving within 15 minutes of schedule.
  - **PLF (Passenger Load Factor):** $\text{RPK} / \text{ASK} \times 100$ (seat utilization).
  - **ASK (Available Seat Kilometres):** $\text{Seats} \times \text{Distance flown}$.
  - **CASK / RASK:** Cost / Revenue per Available Seat Kilometre.
- **Operational Relevance:** Because IndiGo's turnaround buffers are tight, **Late Aircraft Delay** propagation (39.35% of delay minutes in our US BTS analysis) is the exact operational mechanism that predictive risk scoring and MILP aircraft recovery address.
