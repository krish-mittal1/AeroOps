import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ALL_PATH = Path("data/processed/flights_q1_all.parquet")
CLEAN_PATH = Path("data/processed/flights_q1_clean.parquet")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def run_eda_v2():
    df_all = pd.read_parquet(ALL_PATH)
    df = pd.read_parquet(CLEAN_PATH)

    # 1. Cancellation breakdown
    canc_map = {"A": "Carrier", "B": "Weather", "C": "National Air System", "D": "Security"}
    canc_df = df_all[df_all["CANCELLED"] == 1].copy()
    canc_counts = canc_df["CANCELLATION_REASON"].map(canc_map).value_counts().to_dict()

    # 2. Direct consecutive-leg propagation (same TAIL_NUMBER, same day, airport continuity)
    df_sorted = df.sort_values(["TAIL_NUMBER", "SCHEDULED_DEP_DT"]).copy()
    df_sorted["PREV_TAIL"] = df_sorted["TAIL_NUMBER"].shift(1)
    df_sorted["PREV_DATE"] = df_sorted["SCHEDULED_DEP_DT"].dt.date.shift(1)
    df_sorted["PREV_DEST"] = df_sorted["DESTINATION_AIRPORT"].shift(1)
    df_sorted["PREV_ARR_DELAY"] = df_sorted["ARRIVAL_DELAY"].shift(1)
    df_sorted["PREV_SCHED_ARR"] = df_sorted["SCHEDULED_ARR_DT"].shift(1)

    linked = df_sorted[
        (df_sorted["TAIL_NUMBER"] == df_sorted["PREV_TAIL"])
        & (df_sorted["SCHEDULED_DEP_DT"].dt.date == df_sorted["PREV_DATE"])
        & (df_sorted["ORIGIN_AIRPORT"] == df_sorted["PREV_DEST"])
    ].dropna(subset=["PREV_ARR_DELAY", "DEPARTURE_DELAY"]).copy()

    linked["TURNAROUND_BUFFER_MIN"] = (
        linked["SCHEDULED_DEP_DT"] - linked["PREV_SCHED_ARR"]
    ).dt.total_seconds() / 60.0

    pearson_r, pearson_p = stats.pearsonr(linked["PREV_ARR_DELAY"], linked["DEPARTURE_DELAY"])
    spearman_rho, spearman_p = stats.spearmanr(linked["PREV_ARR_DELAY"], linked["DEPARTURE_DELAY"])

    late_in = linked[linked["PREV_ARR_DELAY"] >= 15]["DEPARTURE_DELAY"]
    ontime_in = linked[linked["PREV_ARR_DELAY"] < 15]["DEPARTURE_DELAY"]

    stats_summary = {
        "cancellation_breakdown": {str(k): int(v) for k, v in canc_counts.items()},
        "consecutive_leg_analysis": {
            "total_linked_legs": int(len(linked)),
            "pearson_r": round(float(pearson_r), 4),
            "pearson_p_value": float(pearson_p),
            "spearman_rho": round(float(spearman_rho), 4),
            "avg_next_dep_delay_when_inbound_late_15m": round(float(late_in.mean()), 2),
            "avg_next_dep_delay_when_inbound_ontime": round(float(ontime_in.mean()), 2),
            "median_turnaround_buffer_min": round(float(linked["TURNAROUND_BUFFER_MIN"].median()), 1),
            "note": "Correlation between consecutive legs is strong, but shared airport/weather shocks can act as confounders.",
        },
    }

    with open(REPORTS_DIR / "eda_v2_stats.json", "w") as f:
        json.dump(stats_summary, f, indent=2)

    print("EDA V2 complete:", stats_summary["consecutive_leg_analysis"])


if __name__ == "__main__":
    run_eda_v2()
