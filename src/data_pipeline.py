import json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

RAW_Q1_PATH = Path("data/processed/flights_q1.parquet")
AIRPORTS_PATH = Path("data/raw/airports.csv")
OUT_ALL_PATH = Path("data/processed/flights_q1_all.parquet")
OUT_CLEAN_PATH = Path("data/processed/flights_q1_clean.parquet")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

STATE_TO_TZ = {
    "ME": "America/New_York", "NH": "America/New_York", "VT": "America/New_York", "MA": "America/New_York",
    "RI": "America/New_York", "CT": "America/New_York", "NY": "America/New_York", "NJ": "America/New_York",
    "PA": "America/New_York", "DE": "America/New_York", "MD": "America/New_York", "DC": "America/New_York",
    "VA": "America/New_York", "WV": "America/New_York", "NC": "America/New_York", "SC": "America/New_York",
    "GA": "America/New_York", "FL": "America/New_York", "OH": "America/New_York", "MI": "America/New_York",
    "IN": "America/Indiana/Indianapolis", "KY": "America/New_York",
    "TN": "America/Chicago", "AL": "America/Chicago", "MS": "America/Chicago", "WI": "America/Chicago",
    "IL": "America/Chicago", "MN": "America/Chicago", "IA": "America/Chicago", "MO": "America/Chicago",
    "AR": "America/Chicago", "LA": "America/Chicago", "ND": "America/Chicago", "SD": "America/Chicago",
    "NE": "America/Chicago", "KS": "America/Chicago", "OK": "America/Chicago", "TX": "America/Chicago",
    "MT": "America/Denver", "WY": "America/Denver", "CO": "America/Denver", "NM": "America/Denver",
    "ID": "America/Boise", "UT": "America/Denver", "AZ": "America/Phoenix",
    "WA": "America/Los_Angeles", "OR": "America/Los_Angeles", "CA": "America/Los_Angeles", "NV": "America/Los_Angeles",
    "AK": "America/Anchorage", "HI": "Pacific/Honolulu",
    "PR": "America/Puerto_Rico", "VI": "America/Puerto_Rico", "GU": "Pacific/Guam", "AS": "Pacific/Pago_Pago",
}


def parse_hhmm_datetime(df: pd.DataFrame, col: str) -> pd.Series:
    """Parse US DOT HHMM integer column into local naive datetime, advancing 2400 by +1 day."""
    vals = df[col].fillna(-1).astype(int)
    is_2400 = vals == 2400
    hhmm = vals.where(~is_2400, 0).astype(str).str.zfill(4)
    base_date = pd.to_datetime(
        df["YEAR"].astype(str) + "-" + df["MONTH"].astype(str).str.zfill(2) + "-" + df["DAY"].astype(str).str.zfill(2)
    )
    dt = pd.to_datetime(base_date.dt.strftime("%Y-%m-%d") + " " + hhmm.str[:2] + ":" + hhmm.str[2:], errors="coerce")
    return dt + pd.to_timedelta(is_2400.astype(int), unit="D")


def local_to_utc(dt_series: pd.Series, tz_series: pd.Series) -> pd.Series:
    """Convert local naive timestamps to UTC using airport IANA timezones (handles DST)."""
    out = pd.Series(pd.NaT, index=dt_series.index, dtype="datetime64[ns, UTC]")
    for tz_name, idx in tz_series.groupby(tz_series).groups.items():
        try:
            tz = ZoneInfo(str(tz_name))
            localized = dt_series.loc[idx].dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
            out.loc[idx] = localized.dt.tz_convert("UTC")
        except Exception:
            continue
    return out


def run_data_pipeline():
    df = pd.read_parquet(RAW_Q1_PATH)
    airports = pd.read_csv(AIRPORTS_PATH)
    airport_tz_map = dict(zip(airports["IATA_CODE"], airports["STATE"].map(STATE_TO_TZ).fillna("America/New_York")))

    initial_rows = len(df)
    dup_key = ["YEAR", "MONTH", "DAY", "AIRLINE", "FLIGHT_NUMBER", "ORIGIN_AIRPORT", "SCHEDULED_DEPARTURE"]
    duplicates_found = int(df.duplicated(subset=dup_key).sum())
    if duplicates_found > 0:
        df = df.drop_duplicates(subset=dup_key, keep="first").copy()

    midnight_2400_count = int((df["SCHEDULED_DEPARTURE"] == 2400).sum())
    df["SCHEDULED_DEP_DT"] = parse_hhmm_datetime(df, "SCHEDULED_DEPARTURE")
    df["DEP_HOUR"] = df["SCHEDULED_DEP_DT"].dt.hour
    df["ORIGIN_TZ"] = df["ORIGIN_AIRPORT"].map(airport_tz_map).fillna("America/New_York")
    df["SCHEDULED_DEP_UTC"] = local_to_utc(df["SCHEDULED_DEP_DT"], df["ORIGIN_TZ"])
    df["IS_DELAYED_15"] = np.where(df["CANCELLED"] == 0, (df["ARRIVAL_DELAY"] >= 15).astype(float), np.nan)

    df.to_parquet(OUT_ALL_PATH, index=False)

    df_clean = df[df["CANCELLED"] == 0].dropna(subset=["ARRIVAL_DELAY", "TAIL_NUMBER", "SCHEDULED_TIME", "SCHEDULED_DEP_UTC"]).copy()
    df_clean["IS_DELAYED_15"] = df_clean["IS_DELAYED_15"].astype(int)
    df_clean["SCHEDULED_ARR_UTC"] = df_clean["SCHEDULED_DEP_UTC"] + pd.to_timedelta(df_clean["SCHEDULED_TIME"], unit="m")
    df_clean["ACTUAL_ARR_UTC"] = df_clean["SCHEDULED_ARR_UTC"] + pd.to_timedelta(df_clean["ARRIVAL_DELAY"], unit="m")
    df_clean.to_parquet(OUT_CLEAN_PATH, index=False)

    dq_report = {
        "provenance": "US DOT BTS 2015 Flight Delays (Q1: Jan-Mar 2015)",
        "timezone_handling": "Airport-state mapped to IANA ZoneInfo with DST -> UTC timeline",
        "initial_q1_rows": initial_rows,
        "duplicates_removed": duplicates_found,
        "midnight_2400_timestamps_fixed": midnight_2400_count,
        "cancelled_flights_preserved": int((df["CANCELLED"] == 1).sum()),
        "operated_clean_rows": int(len(df_clean)),
        "overall_delay_rate_pct": round(float(df_clean["IS_DELAYED_15"].mean() * 100), 2),
        "cancellation_rate_pct": round(float((df["CANCELLED"] == 1).mean() * 100), 2),
    }
    with open(REPORTS_DIR / "data_quality_report.json", "w") as f:
        json.dump(dq_report, f, indent=2)

    print("Data pipeline (UTC) complete:", dq_report)


if __name__ == "__main__":
    run_data_pipeline()
