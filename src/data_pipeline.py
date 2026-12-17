import json
from pathlib import Path
import numpy as np
import pandas as pd

RAW_Q1_PATH = Path("data/processed/flights_q1.parquet")
OUT_ALL_PATH = Path("data/processed/flights_q1_all.parquet")
OUT_CLEAN_PATH = Path("data/processed/flights_q1_clean.parquet")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def parse_hhmm_datetime(df: pd.DataFrame, col: str) -> pd.Series:
    """
    Parse US DOT HHMM integer column into timezone-naive local datetime.
    Correctly handles 2400 by advancing to 00:00 of the next day.
    """
    vals = df[col].fillna(-1).astype(int)
    is_2400 = vals == 2400
    hhmm = vals.where(~is_2400, 0).astype(str).str.zfill(4)
    base_date = pd.to_datetime(
        df["YEAR"].astype(str)
        + "-"
        + df["MONTH"].astype(str).str.zfill(2)
        + "-"
        + df["DAY"].astype(str).str.zfill(2)
    )
    dt = pd.to_datetime(
        base_date.dt.strftime("%Y-%m-%d") + " " + hhmm.str[:2] + ":" + hhmm.str[2:],
        errors="coerce",
    )
    dt = dt + pd.to_timedelta(is_2400.astype(int), unit="D")
    return dt


def run_data_pipeline():
    df = pd.read_parquet(RAW_Q1_PATH)
    initial_rows = len(df)

    # Deduplicate on natural flight key if any exact duplicates exist
    dup_key = ["YEAR", "MONTH", "DAY", "AIRLINE", "FLIGHT_NUMBER", "ORIGIN_AIRPORT", "SCHEDULED_DEPARTURE"]
    duplicates_found = int(df.duplicated(subset=dup_key).sum())
    if duplicates_found > 0:
        df = df.drop_duplicates(subset=dup_key, keep="first").copy()

    # Parse scheduled departure timestamp
    midnight_2400_count = int((df["SCHEDULED_DEPARTURE"] == 2400).sum())
    df["SCHEDULED_DEP_DT"] = parse_hhmm_datetime(df, "SCHEDULED_DEPARTURE")
    df["DEP_HOUR"] = df["SCHEDULED_DEP_DT"].dt.hour
    df["IS_DELAYED_15"] = np.where(
        df["CANCELLED"] == 0, (df["ARRIVAL_DELAY"] >= 15).astype(float), np.nan
    )

    # Save full analytical dataset (including cancelled flights)
    df.to_parquet(OUT_ALL_PATH, index=False)

    # Operated flights dataset for ML & rotation simulation
    df_clean = df[df["CANCELLED"] == 0].dropna(subset=["ARRIVAL_DELAY", "TAIL_NUMBER", "SCHEDULED_TIME"]).copy()
    df_clean["IS_DELAYED_15"] = df_clean["IS_DELAYED_15"].astype(int)
    df_clean["SCHEDULED_ARR_DT"] = df_clean["SCHEDULED_DEP_DT"] + pd.to_timedelta(
        df_clean["SCHEDULED_TIME"], unit="m"
    )
    df_clean.to_parquet(OUT_CLEAN_PATH, index=False)

    dq_report = {
        "provenance": "US DOT BTS 2015 Flight Delays (Q1: Jan-Mar 2015)",
        "initial_q1_rows": initial_rows,
        "duplicates_removed": duplicates_found,
        "midnight_2400_timestamps_fixed": midnight_2400_count,
        "cancelled_flights_preserved": int((df["CANCELLED"] == 1).sum()),
        "diverted_flights": int((df["DIVERTED"] == 1).sum()),
        "operated_clean_rows": int(len(df_clean)),
        "missing_tail_numbers_in_raw_q1": int(df["TAIL_NUMBER"].isna().sum()),
        "overall_delay_rate_pct": round(float(df_clean["IS_DELAYED_15"].mean() * 100), 2),
        "cancellation_rate_pct": round(float((df["CANCELLED"] == 1).mean() * 100), 2),
    }

    with open(REPORTS_DIR / "data_quality_report.json", "w") as f:
        json.dump(dq_report, f, indent=2)

    print("Data pipeline complete:", dq_report)


if __name__ == "__main__":
    run_data_pipeline()
