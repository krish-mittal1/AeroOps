import json
from pathlib import Path
import pandas as pd

CLEAN_PATH = Path("data/processed/flights_q1_clean.parquet")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def audit_and_simulate_day(month: int = 3, day: int = 15, min_turnaround_min: float = 35.0):
    df = pd.read_parquet(CLEAN_PATH)
    df_day = df[(df["MONTH"] == month) & (df["DAY"] == day)].sort_values(["TAIL_NUMBER", "SCHEDULED_DEP_DT"]).copy()

    total_tails = int(df_day["TAIL_NUMBER"].nunique())
    broken_continuity = 0
    unrealistic_turnaround = 0
    valid_chains = 0
    sim_errors = []

    for tail, group in df_day.groupby("TAIL_NUMBER"):
        legs = group.to_dict(orient="records")
        if len(legs) < 2:
            continue
        chain_valid = True
        curr_delay = max(0.0, float(legs[0]["ARRIVAL_DELAY"]))
        for i in range(1, len(legs)):
            prev_leg = legs[i - 1]
            curr_leg = legs[i]
            if prev_leg["DESTINATION_AIRPORT"] != curr_leg["ORIGIN_AIRPORT"]:
                broken_continuity += 1
                chain_valid = False
                break
            turnaround = (curr_leg["SCHEDULED_DEP_DT"] - prev_leg["SCHEDULED_ARR_DT"]).total_seconds() / 60.0
            if turnaround < 15.0:
                unrealistic_turnaround += 1
                chain_valid = False
                break
            buffer = max(0.0, turnaround - min_turnaround_min)
            prop_delay = max(0.0, curr_delay - buffer)
            actual_dep_delay = max(0.0, float(curr_leg["DEPARTURE_DELAY"]))
            sim_errors.append(abs(prop_delay - actual_dep_delay))
            curr_delay = max(prop_delay, actual_dep_delay)
        if chain_valid:
            valid_chains += 1

    mae = round(sum(sim_errors) / len(sim_errors), 2) if sim_errors else 0.0
    report = {
        "date": f"2015-{month:02d}-{day:02d}",
        "total_aircraft_tails": total_tails,
        "valid_multi_leg_chains": valid_chains,
        "broken_airport_continuity": broken_continuity,
        "unrealistic_turnaround_lt_15m": unrealistic_turnaround,
        "linked_legs_evaluated": len(sim_errors),
        "propagation_mae_vs_actual_min": mae,
        "assumptions": {
            "min_turnaround_min": min_turnaround_min,
            "note": "Deterministic propagation assumes constant en-route flight time and no unscheduled aircraft swaps.",
        },
    }

    with open(REPORTS_DIR / "rotation_validation.json", "w") as f:
        json.dump(report, f, indent=2)

    print("Rotation validation complete:", report)


if __name__ == "__main__":
    audit_and_simulate_day()
