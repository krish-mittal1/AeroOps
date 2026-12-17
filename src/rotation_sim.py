import json
from pathlib import Path
import pandas as pd
import networkx as nx

DATA_PATH = Path("data/processed/flights_q1_clean.parquet")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def build_rotation_graph(df_day: pd.DataFrame) -> nx.DiGraph:
    """Reconstruct directed aircraft rotation graph for a single day."""
    G = nx.DiGraph()
    df_sorted = df_day.sort_values(["TAIL_NUMBER", "SCHEDULED_DEP_DT"]).copy()

    for tail, group in df_sorted.groupby("TAIL_NUMBER"):
        legs = group.to_dict(orient="records")
        for i, leg in enumerate(legs):
            node_id = f"{tail}_{leg['FLIGHT_NUMBER']}_{i}"
            G.add_node(
                node_id,
                tail=tail,
                flight_num=int(leg["FLIGHT_NUMBER"]),
                origin=leg["ORIGIN_AIRPORT"],
                dest=leg["DESTINATION_AIRPORT"],
                sched_dep=leg["SCHEDULED_DEP_DT"],
                sched_time=float(leg["SCHEDULED_TIME"]),
                actual_arr_delay=float(leg["ARRIVAL_DELAY"]),
            )
            if i > 0:
                prev_leg = legs[i - 1]
                prev_node = f"{tail}_{prev_leg['FLIGHT_NUMBER']}_{i-1}"
                # Check airport continuity
                continuous = prev_leg["DESTINATION_AIRPORT"] == leg["ORIGIN_AIRPORT"]
                prev_sched_arr = prev_leg["SCHEDULED_DEP_DT"] + pd.Timedelta(
                    minutes=float(prev_leg["SCHEDULED_TIME"])
                )
                turnaround_min = (leg["SCHEDULED_DEP_DT"] - prev_sched_arr).total_seconds() / 60.0
                G.add_edge(
                    prev_node,
                    node_id,
                    continuous=continuous,
                    scheduled_turnaround_min=round(turnaround_min, 1),
                )
    return G


def simulate_propagation(
    legs: list[dict], initial_delay_min: float, min_turnaround_min: float = 35.0
) -> list[dict]:
    """Simulate delay propagation across an aircraft's daily rotation."""
    results = []
    current_delay = initial_delay_min

    for i, leg in enumerate(legs):
        if i == 0:
            prop_delay = initial_delay_min
        else:
            prev_leg = legs[i - 1]
            prev_sched_arr = prev_leg["SCHEDULED_DEP_DT"] + pd.Timedelta(
                minutes=float(prev_leg["SCHEDULED_TIME"])
            )
            sched_turnaround = (leg["SCHEDULED_DEP_DT"] - prev_sched_arr).total_seconds() / 60.0
            recoverable_buffer = max(0.0, sched_turnaround - min_turnaround_min)
            prop_delay = max(0.0, current_delay - recoverable_buffer)

        current_delay = prop_delay
        results.append(
            {
                "leg": i + 1,
                "flight_number": int(leg["FLIGHT_NUMBER"]),
                "route": f"{leg['ORIGIN_AIRPORT']} -> {leg['DESTINATION_AIRPORT']}",
                "simulated_delay_min": round(prop_delay, 1),
                "actual_arr_delay_min": round(float(leg["ARRIVAL_DELAY"]), 1),
            }
        )
    return results


def run_sample_simulation():
    df = pd.read_parquet(DATA_PATH)
    df_day = df[(df["MONTH"] == 3) & (df["DAY"] == 15)].copy()

    # Pick a high-utilization tail number with >= 4 legs
    tail_counts = df_day["TAIL_NUMBER"].value_counts()
    sample_tail = tail_counts[tail_counts >= 4].index[0]
    legs = (
        df_day[df_day["TAIL_NUMBER"] == sample_tail]
        .sort_values("SCHEDULED_DEP_DT")
        .to_dict(orient="records")
    )

    sim_60 = simulate_propagation(legs, initial_delay_min=60.0, min_turnaround_min=35.0)
    total_sim_delay = sum(x["simulated_delay_min"] for x in sim_60)

    report = {
        "date": "2015-03-15",
        "sample_tail_number": sample_tail,
        "num_legs": len(legs),
        "initial_shock_min": 60.0,
        "min_turnaround_min": 35.0,
        "total_propagated_delay_min": round(total_sim_delay, 1),
        "legs": sim_60,
    }

    with open(REPORTS_DIR / "rotation_sim_sample.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"Rotation simulation complete for {sample_tail} ({len(legs)} legs). Total propagated delay: {total_sim_delay:.1f} min")


if __name__ == "__main__":
    run_sample_simulation()
