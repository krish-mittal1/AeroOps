import json
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def solve_aircraft_recovery(swap_penalty_cost: float = 500.0, delay_cost_per_min: float = 60.0):
    """
    Mixed-Integer Linear Program (MILP) for single-hub aircraft recovery using scipy.optimize.milp.
    Assigns available aircraft to outbound flights to minimize total weighted delay + swap cost.
    """
    aircraft = ["A1_Delayed", "A2_OnTime", "A3_Standby"]
    flights = ["F1_HighPriority", "F2_MediumPriority", "F3_LowPriority"]
    n_a, n_f = len(aircraft), len(flights)

    ready_time = {"A1_Delayed": 95, "A2_OnTime": 10, "A3_Standby": 0}
    sched_dep = {"F1_HighPriority": 15, "F2_MediumPriority": 45, "F3_LowPriority": 90}
    priority_weight = {"F1_HighPriority": 2.0, "F2_MediumPriority": 1.2, "F3_LowPriority": 0.8}
    original_assign = {
        ("A1_Delayed", "F1_HighPriority"): 1,
        ("A2_OnTime", "F2_MediumPriority"): 1,
        ("A3_Standby", "F3_LowPriority"): 1,
    }

    # Baseline cost (no swaps)
    baseline_delay = 0.0
    baseline_cost = 0.0
    for (a, f), assigned in original_assign.items():
        if assigned == 1:
            d = max(0, ready_time[a] - sched_dep[f])
            baseline_delay += d
            baseline_cost += d * delay_cost_per_min * priority_weight[f]

    # Cost vector c of length n_a * n_f
    c = np.zeros(n_a * n_f)
    delays = np.zeros(n_a * n_f)
    swaps_vec = np.zeros(n_a * n_f)
    for i, a in enumerate(aircraft):
        for j, f in enumerate(flights):
            idx = i * n_f + j
            d = max(0, ready_time[a] - sched_dep[f])
            is_swap = 0 if original_assign.get((a, f), 0) == 1 else 1
            delays[idx] = d
            swaps_vec[idx] = is_swap
            c[idx] = (d * delay_cost_per_min * priority_weight[f]) + (is_swap * swap_penalty_cost)

    # Constraints:
    # 1. Each flight gets exactly 1 aircraft (n_f equality constraints)
    # 2. Each aircraft gets at most 1 flight (n_a inequality constraints <= 1)
    A = np.zeros((n_f + n_a, n_a * n_f))
    lb = np.zeros(n_f + n_a)
    ub = np.zeros(n_f + n_a)

    for j in range(n_f):
        for i in range(n_a):
            A[j, i * n_f + j] = 1
        lb[j] = 1
        ub[j] = 1

    for i in range(n_a):
        for j in range(n_f):
            A[n_f + i, i * n_f + j] = 1
        lb[n_f + i] = 0
        ub[n_f + i] = 1

    res = milp(
        c=c,
        integrality=np.ones(n_a * n_f),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, lb, ub),
    )

    x_sol = np.round(res.x).astype(int)
    opt_assignments = []
    opt_delay = 0.0
    swaps = 0
    for i, a in enumerate(aircraft):
        for j, f in enumerate(flights):
            idx = i * n_f + j
            if x_sol[idx] == 1:
                d = float(delays[idx])
                is_swap = bool(swaps_vec[idx] == 1)
                if is_swap:
                    swaps += 1
                opt_delay += d
                opt_assignments.append(
                    {
                        "aircraft": a,
                        "flight": f,
                        "delay_min": d,
                        "swapped": is_swap,
                    }
                )

    opt_cost = float(res.fun)
    return {
        "swap_penalty_cost": swap_penalty_cost,
        "baseline_total_delay_min": baseline_delay,
        "baseline_cost_usd": round(baseline_cost, 2),
        "optimized_total_delay_min": opt_delay,
        "optimized_cost_usd": round(opt_cost, 2),
        "delay_reduction_min": baseline_delay - opt_delay,
        "estimated_net_savings_usd": round(baseline_cost - opt_cost, 2),
        "swaps_executed": swaps,
        "assignments": opt_assignments,
    }


def run_optimization_suite():
    base_res = solve_aircraft_recovery(swap_penalty_cost=500.0)
    sensitivity = [
        solve_aircraft_recovery(swap_penalty_cost=p)
        for p in [250.0, 500.0, 1000.0, 2000.0, 5000.0]
    ]

    output = {
        "primary_scenario": base_res,
        "sensitivity_analysis": sensitivity,
        "assumptions": {
            "delay_cost_per_min_usd": 60.0,
            "note": "Simulated operational savings based on assumed delay & swap costs; not actual airline financial data.",
        },
    }

    with open(REPORTS_DIR / "optimization_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("OR Optimization complete. Saved reports/optimization_results.json")
    print(f"Baseline delay: {base_res['baseline_total_delay_min']} min -> Optimized: {base_res['optimized_total_delay_min']} min")


if __name__ == "__main__":
    run_optimization_suite()
