import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path("data/processed/flights_q1_clean.parquet")
AIRLINES_PATH = Path("data/raw/airlines.csv")
OUT_DIR = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_eda():
    df = pd.read_parquet(DATA_PATH)
    airlines = pd.read_csv(AIRLINES_PATH)

    # 1. Airline performance
    airline_perf = (
        df.groupby("AIRLINE")["IS_DELAYED_15"]
        .agg(flights="count", delay_rate="mean")
        .reset_index()
        .merge(airlines, left_on="AIRLINE", right_on="IATA_CODE", how="left")
        .sort_values("delay_rate", ascending=False)
    )
    airline_perf["delay_rate_pct"] = (airline_perf["delay_rate"] * 100).round(2)

    # 2. Hourly delay propagation curve
    df["DEP_HOUR"] = df["SCHEDULED_DEP_DT"].dt.hour
    hourly_perf = (
        df.groupby("DEP_HOUR")["IS_DELAYED_15"]
        .agg(flights="count", delay_rate="mean")
        .reset_index()
    )
    hourly_perf["delay_rate_pct"] = (hourly_perf["delay_rate"] * 100).round(2)

    # 3. Delay causes breakdown
    causes = [
        "AIRLINE_DELAY",
        "WEATHER_DELAY",
        "AIR_SYSTEM_DELAY",
        "LATE_AIRCRAFT_DELAY",
        "SECURITY_DELAY",
    ]
    cause_totals = df[causes].sum().sort_values(ascending=False)
    total_cause_mins = cause_totals.sum()
    cause_pct = (cause_totals / total_cause_mins * 100).round(2)

    # 4. Top 10 worst origin airports (min 5,000 flights)
    airport_perf = (
        df.groupby("ORIGIN_AIRPORT")["IS_DELAYED_15"]
        .agg(flights="count", delay_rate="mean")
        .reset_index()
    )
    airport_perf = airport_perf[airport_perf["flights"] >= 5000].sort_values(
        "delay_rate", ascending=False
    )
    airport_perf["delay_rate_pct"] = (airport_perf["delay_rate"] * 100).round(2)

    summary = {
        "total_operated_flights": int(len(df)),
        "overall_delay_rate_pct": round(float(df["IS_DELAYED_15"].mean() * 100), 2),
        "avg_arrival_delay_min": round(float(df["ARRIVAL_DELAY"].mean()), 2),
        "airline_performance": airline_perf[
            ["IATA_CODE", "AIRLINE_y", "flights", "delay_rate_pct"]
        ]
        .rename(columns={"AIRLINE_y": "AIRLINE_NAME"})
        .to_dict(orient="records"),
        "hourly_delay_rate": hourly_perf[
            ["DEP_HOUR", "flights", "delay_rate_pct"]
        ].to_dict(orient="records"),
        "delay_causes_minutes": {k: int(v) for k, v in cause_totals.items()},
        "delay_causes_pct": {k: float(v) for k, v in cause_pct.items()},
        "top_10_delayed_airports": airport_perf.head(10)[
            ["ORIGIN_AIRPORT", "flights", "delay_rate_pct"]
        ].to_dict(orient="records"),
    }

    with open(OUT_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Generate clean plots
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.lineplot(data=hourly_perf, x="DEP_HOUR", y="delay_rate_pct", marker="o", ax=axes[0], color="#1f77b4")
    axes[0].set_title("Delay Rate (>=15m) by Departure Hour (Delay Propagation)")
    axes[0].set_xlabel("Scheduled Departure Hour")
    axes[0].set_ylabel("Delay Rate (%)")

    sns.barplot(x=cause_pct.values, y=cause_pct.index, ax=axes[1], palette="viridis")
    axes[1].set_title("Share of Total Delay Minutes by Cause")
    axes[1].set_xlabel("Share (%)")
    axes[1].set_ylabel("Delay Cause")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_charts.png", dpi=150)
    plt.close()

    print("EDA complete. Saved reports/eda_summary.json and reports/eda_charts.png")
    print("Overall delay rate:", summary["overall_delay_rate_pct"], "%")
    print("Delay causes (%):", summary["delay_causes_pct"])


if __name__ == "__main__":
    run_eda()
