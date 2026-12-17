import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def solve_scenario(
    n_aircraft: int,
    n_flights: int,
    ready_times: np.ndarray,
    sched_deps: np.ndarray,
    priority_weights: np.ndarray,
    delay_cost_per_min: float,
    swap_penalty: float,
):
    if n_aircraft < n_flights:
        return {"feasible": False, "runtime_ms": 0.0}

    # Original assignment: aircraft i -> flight i for i < n_flights
    orig_delay = 0.0
    orig_cost = 0.0
    for j in range(n_flights):
        d = max(0.0, float(ready_times[j] - sched_deps[j]))
        orig_delay += d
        orig_cost += d * delay_cost_per_min * priority_weights[j]

    # Greedy heuristic: sort flights by priority desc, assign earliest available aircraft
    greedy_order = np.argsort(-priority_weights)
    avail = set(range(n_aircraft))
    greedy_delay = 0.0
    greedy_cost = 0.0
    for j in greedy_order:
        best_a = min(avail, key=lambda a: max(0.0, ready_times[a] - sched_deps[j]))
        avail.remove(best_a)
        d = max(0.0, float(ready_times[best_a] - sched_deps[j]))
        is_swap = 1 if best_a != j else 0
        greedy_delay += d
        greedy_cost += d * delay_cost_per_min * priority_weights[j] + is_swap * swap_penalty

    # MILP formulation
    t0 = time.perf_counter()
    c = np.zeros(n_aircraft * n_flights)
    delays = np.zeros(n_aircraft * n_flights)
    for i in range(n_aircraft):
        for j in range(n_flights):
            idx = i * n_flights + j
            d = max(0.0, float(ready_times[i] - sched_deps[j]))
            is_swap = 0 if i == j else 1
            delays[idx] = d
            c[idx] = d * delay_cost_per_min * priority_weights[j] + is_swap * swap_penalty

    A = np.zeros((n_flights + n_aircraft, n_aircraft * n_flights))
    lb = np.zeros(n_flights + n_aircraft)
    ub = np.zeros(n_flights + n_aircraft)
    for j in range(n_flights):
        for i in range(n_aircraft):
            A[j, i * n_flights + j] = 1
        lb[j] = 1
        ub[j] = 1
    for i in range(n_aircraft):
        for j in range(n_flights):
            A[n_flights + i, i * n_flights + j] = 1
        lb[n_flights + i] = 0
        ub[n_flights + i] = 1

    res = milp(
        c=c,
        integrality=np.ones(n_aircraft * n_flights),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, lb, ub),
    )
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    if not res.success:
        return {"feasible": False, "runtime_ms": runtime_ms}

    x_sol = np.round(res.x).astype(int)
    milp_delay = float(np.sum(delays * x_sol))
    milp_cost = float(res.fun)

    return {
        "feasible": True,
        "runtime_ms": round(runtime_ms, 3),
        "orig_delay_min": round(orig_delay, 2),
        "greedy_delay_min": round(greedy_delay, 2),
        "milp_delay_min": round(milp_delay, 2),
        "delay_reduction_vs_orig_min": round(orig_delay - milp_delay, 2),
        "delay_reduction_vs_greedy_min": round(greedy_delay - milp_delay, 2),
        "simulated_net_savings_usd": round(orig_cost - milp_cost, 2),
    }


def run_benchmark_100():
    rng = np.random.default_rng(42)
    scenarios = []
    for s in range(100):
        n_flights = int(rng.integers(4, 8))
        n_aircraft = n_flights + int(rng.integers(0, 3))
        sched_deps = np.sort(rng.uniform(10, 180, size=n_flights))
        # Inject disruption on 1-2 aircraft
        ready_times = np.zeros(n_aircraft)
        ready_times[:n_flights] = sched_deps - rng.uniform(0, 15, size=n_flights)
        disrupted_idx = rng.choice(n_flights, size=int(rng.integers(1, 3)), replace=False)
        ready_times[disrupted_idx] += rng.uniform(25, 160, size=len(disrupted_idx))
        if n_aircraft > n_flights:
            ready_times[n_flights:] = rng.uniform(0, 40, size=n_aircraft - n_flights)

        weights = rng.uniform(0.8, 2.5, size=n_flights)
        delay_cost = float(rng.choice([40.0, 60.0, 90.0]))
        swap_pen = float(rng.choice([300.0, 500.0, 1000.0]))

        scenarios.append(
            solve_scenario(n_aircraft, n_flights, ready_times, sched_deps, weights, delay_cost, swap_pen)
        )

    feasible = [x for x in scenarios if x["feasible"]]
    red_orig = [x["delay_reduction_vs_orig_min"] for x in feasible]
    red_greedy = [x["delay_reduction_vs_greedy_min"] for x in feasible]
    savings = [x["simulated_net_savings_usd"] for x in feasible]
    runtimes = [x["runtime_ms"] for x in feasible]

    summary = {
        "formulation": "Simplified single-hub aircraft-to-flight binary MILP (compatible aircraft assumed at same hub; no crew/FDTL or downstream rotation constraints).",
        "total_scenarios": len(scenarios),
        "feasible_scenarios": len(feasible),
        "infeasible_scenarios": len(scenarios) - len(feasible),
        "feasibility_rate_pct": round(len(feasible) / len(scenarios) * 100, 2),
        "orig_mean_delay_min": round(float(np.mean([x["orig_delay_min"] for x in feasible])), 2),
        "greedy_mean_delay_min": round(float(np.mean([x["greedy_delay_min"] for x in feasible])), 2),
        "milp_mean_delay_min": round(float(np.mean([x["milp_delay_min"] for x in feasible])), 2),
        "mean_delay_reduction_min": round(float(np.mean(red_orig)), 2),
        "median_delay_reduction_min": round(float(np.median(red_orig)), 2),
        "worst_case_delay_reduction_min": round(float(np.min(red_orig)), 2),
        "zero_improvement_cases": int(sum(1 for r in red_orig if r <= 0)),
        "mean_delay_reduction_vs_greedy_min": round(float(np.mean(red_greedy)), 2),
        "max_delay_reduction_min": round(float(np.max(red_orig)), 2),
        "mean_simulated_savings_usd": round(float(np.mean(savings)), 2),
        "mean_solver_runtime_ms": round(float(np.mean(runtimes)), 2),
        "note": "All financial figures are simulated under assumed delay/swap costs, not actual airline savings.",
    }

    with open(REPORTS_DIR / "or_benchmark_100.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("OR 100-scenario benchmark complete:", summary)


if __name__ == "__main__":
    run_benchmark_100()
