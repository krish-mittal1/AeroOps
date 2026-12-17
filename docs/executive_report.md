# AeroOps Intelligence — Executive Report & Interview Brief

## 1. Executive Summary
**AeroOps Intelligence** is an end-to-end airline operational intelligence, predictive analytics, and mathematical optimization prototype built on **1,356,814 operated US BTS flights (Q1 2015)**.

- **Problem:** Tight aircraft turnarounds cause early-morning disruptions to cascade across daily aircraft rotations.
- **Key Finding:** **39.35%** of all delay minutes are caused by **Late Aircraft Delay** (cascading propagation), and departure delay rates nearly **triple** from **9.71%** at 05:00 AM to **27.81%** at 06:00 PM.
- **Predictive ML:** Using strictly pre-departure schedule features (zero data leakage) on a chronological split (Train: Jan–Feb, Test: Mar), **XGBoost** achieved **0.6215 ROC-AUC** and **0.2699 PR-AUC** (vs. 0.5000 / 0.1960 majority baseline).
- **Prescriptive OR:** A Mixed-Integer Linear Program (`scipy.optimize.milp`) for single-hub aircraft recovery reduced total weighted delay from **80.0 min to 5.0 min** in our primary disruption scenario by swapping a standby/on-time aircraft onto a high-priority flight.

---

## 2. Three-Level Interview Pitch (IndiGo IAL — DDS)

### 30-Second Recruiter Pitch
> "I built **AeroOps Intelligence**, an airline operational analytics and optimization platform on 1.35M+ US BTS flights. I found that ~39% of delay minutes come from cascading late-aircraft propagation, trained a leak-free XGBoost model to flag high-risk flights pre-departure, simulated multi-leg aircraft rotations, and built a Mixed-Integer Linear Program that cuts hub disruption delay from 80 minutes to 5 minutes."

### 3-Minute Business Stakeholder Pitch
> "Airlines—especially Low-Cost Carriers like IndiGo—rely on high aircraft utilization and tight 30-minute turnarounds. When a morning flight is delayed, that delay cascades across the rest of the day's rotation.
> In AeroOps Intelligence, I analyzed 1.35M flights and proved that delay rates nearly triple from 5 AM (9.7%) to 6 PM (27.8%), with Late Aircraft Delay accounting for 39.35% of all delay minutes.
> To move from reactive to proactive operations, I built:
> 1. **A pre-departure ML risk scorer** (XGBoost, chronological split) to flag high-risk flights before takeoff.
> 2. **A directed-graph rotation simulator** to quantify how much delay propagates across an aircraft's daily legs.
> 3. **An Operations Research recovery optimizer (MILP)** that evaluates aircraft swaps at a hub, balancing delay costs against swap penalties—cutting simulated hub delay from 80 min to 5 min."

### Key Technical Defense Points
- **Why is ROC-AUC 0.62 and not 0.95?** Because we strictly excluded post-departure leakage (`DEPARTURE_DELAY`, `TAXI_OUT`, `AIR_TIME`). Pre-departure schedule features alone cannot predict sudden weather or ATC shocks, which is why operational recovery (OR) is essential alongside ML.
- **Why `scipy.optimize.milp`?** Formulated as a binary assignment problem ($x_{a,f} \in \{0,1\}$) minimizing weighted delay cost + swap penalty subject to flight coverage and aircraft capacity constraints, with sensitivity analysis across swap penalties.

---

## 3. How to Run the Platform
```powershell
.venv\Scripts\uvicorn.exe app.main:app --reload
```
Open `http://127.0.0.1:8000` in your browser to view the interactive decision-support dashboard, or `http://127.0.0.1:8000/docs` for the FastAPI Swagger UI.
