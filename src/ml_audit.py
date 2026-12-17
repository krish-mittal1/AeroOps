import json
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
import pandas as pd
from src.train_ml_v2 import prepare_features

CLEAN_PATH = Path("data/processed/flights_q1_clean.parquet")
MODEL_PATH = Path("models/xgb_v2_calibrated.pkl")
REPORTS_DIR = Path("reports")


def generate_reliability_diagram():
    df = pd.read_parquet(CLEAN_PATH)
    df = prepare_features(df)

    train_df = df[(df["MONTH"] == 1) | ((df["MONTH"] == 2) & (df["DAY"] <= 21))].copy()
    test_df = df[df["MONTH"] == 3].sample(n=50000, random_state=42).copy()

    global_mean = float(train_df["IS_DELAYED_15"].mean())
    route_stats = train_df.groupby("ROUTE")["IS_DELAYED_15"].agg(["count", "mean"])
    route_rate_map = ((route_stats["count"] * route_stats["mean"] + 20 * global_mean) / (route_stats["count"] + 20)).to_dict()
    test_df["HIST_ROUTE_DELAY_RATE"] = test_df["ROUTE"].map(route_rate_map).fillna(global_mean)

    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    xgb_b = bundle["model"]
    iso_cal = bundle["calibrator"]

    features = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "MONTH", "DAY_OF_WEEK", "DEP_HOUR", "DISTANCE", "SCHEDULED_TIME", "HIST_ROUTE_DELAY_RATE", "INBOUND_DELAY", "TURNAROUND_MIN"]
    y_test = test_df["IS_DELAYED_15"].values
    prob_raw = xgb_b.predict_proba(test_df[features])[:, 1]
    prob_cal = iso_cal.transform(prob_raw)

    frac_raw, mean_raw = calibration_curve(y_test, prob_raw, n_bins=10)
    frac_cal, mean_cal = calibration_curve(y_test, prob_cal, n_bins=10)

    plt.figure(figsize=(7, 5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    plt.plot(mean_raw, frac_raw, "s-", label="XGBoost Raw")
    plt.plot(mean_cal, frac_cal, "o-", label="XGBoost Isotonic Calibrated")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Reliability Diagram (Model B — March Test Set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "reliability_diagram.png", dpi=150)
    plt.close()
    print("Saved reports/reliability_diagram.png")


if __name__ == "__main__":
    generate_reliability_diagram()
