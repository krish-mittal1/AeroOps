import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

CLEAN_PATH = Path("data/processed/flights_q1_clean.parquet")
REPORTS_DIR = Path("reports")
MODELS_DIR = Path("models")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def eval_metrics(name: str, y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "model": name,
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc_avg_precision": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare UTC-ordered rotation features with a strict 30-minute pre-departure cutoff.
    PREV_ARR_DELAY is only used if PREV_ACTUAL_ARR_UTC <= SCHEDULED_DEP_UTC - 30 min.
    """
    df_sorted = df.sort_values(["TAIL_NUMBER", "SCHEDULED_DEP_UTC"]).copy()
    df_sorted["PREV_TAIL"] = df_sorted["TAIL_NUMBER"].shift(1)
    df_sorted["PREV_DEST"] = df_sorted["DESTINATION_AIRPORT"].shift(1)
    df_sorted["PREV_ARR_DELAY"] = df_sorted["ARRIVAL_DELAY"].shift(1)
    df_sorted["PREV_SCHED_ARR_UTC"] = df_sorted["SCHEDULED_ARR_UTC"].shift(1)
    df_sorted["PREV_ACTUAL_ARR_UTC"] = df_sorted["ACTUAL_ARR_UTC"].shift(1)

    cutoff_utc = df_sorted["SCHEDULED_DEP_UTC"] - pd.Timedelta(minutes=30)
    turnaround = (df_sorted["SCHEDULED_DEP_UTC"] - df_sorted["PREV_SCHED_ARR_UTC"]).dt.total_seconds() / 60.0

    same_rot = (
        (df_sorted["TAIL_NUMBER"] == df_sorted["PREV_TAIL"])
        & (df_sorted["ORIGIN_AIRPORT"] == df_sorted["PREV_DEST"])
        & (turnaround >= 15.0)
        & (turnaround <= 720.0)
    )
    landed_by_cutoff = same_rot & (df_sorted["PREV_ACTUAL_ARR_UTC"] <= cutoff_utc)

    df_sorted["INBOUND_DELAY"] = np.where(landed_by_cutoff, df_sorted["PREV_ARR_DELAY"].fillna(0.0), 0.0)
    df_sorted["TURNAROUND_MIN"] = np.where(same_rot, turnaround.clip(15, 720).fillna(120.0), 120.0)
    df_sorted["ROUTE"] = df_sorted["ORIGIN_AIRPORT"] + "_" + df_sorted["DESTINATION_AIRPORT"]
    return df_sorted


def run_ml_v2():
    df = pd.read_parquet(CLEAN_PATH)
    df = prepare_features(df)

    train_df = df[(df["MONTH"] == 1) | ((df["MONTH"] == 2) & (df["DAY"] <= 21))].copy()
    val_df = df[(df["MONTH"] == 2) & (df["DAY"] > 21)].copy()
    test_df = df[df["MONTH"] == 3].copy()

    # Leak-free smoothed route delay rate computed strictly on train_df
    global_mean = float(train_df["IS_DELAYED_15"].mean())
    route_stats = train_df.groupby("ROUTE")["IS_DELAYED_15"].agg(["count", "mean"])
    route_rate_map = ((route_stats["count"] * route_stats["mean"] + 20 * global_mean) / (route_stats["count"] + 20)).to_dict()

    for d in (train_df, val_df, test_df):
        d["HIST_ROUTE_DELAY_RATE"] = d["ROUTE"].map(route_rate_map).fillna(global_mean)

    if len(train_df) > 200000:
        train_df = train_df.sample(n=200000, random_state=42)
    if len(val_df) > 50000:
        val_df = val_df.sample(n=50000, random_state=42)
    if len(test_df) > 100000:
        test_df = test_df.sample(n=100000, random_state=42)

    y_train = train_df["IS_DELAYED_15"].values
    y_val = val_df["IS_DELAYED_15"].values
    y_test = test_df["IS_DELAYED_15"].values

    cat_cols = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
    sched_num = ["MONTH", "DAY_OF_WEEK", "DEP_HOUR", "DISTANCE", "SCHEDULED_TIME", "HIST_ROUTE_DELAY_RATE"]
    ops_num = sched_num + ["INBOUND_DELAY", "TURNAROUND_MIN"]

    results = []
    dummy_maj = DummyClassifier(strategy="most_frequent").fit(train_df[sched_num], y_train)
    results.append(eval_metrics("Majority Baseline", y_test, dummy_maj.predict_proba(test_df[sched_num])[:, 1]))

    dummy_prior = DummyClassifier(strategy="prior").fit(train_df[sched_num], y_train)
    results.append(eval_metrics("Constant-Prob Baseline", y_test, dummy_prior.predict_proba(test_df[sched_num])[:, 1]))

    results.append(eval_metrics("Historical Route Baseline", y_test, test_df["HIST_ROUTE_DELAY_RATE"].values))

    prep_a = ColumnTransformer([
        ("num", StandardScaler(), sched_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=35), cat_cols),
    ])

    lr_a = Pipeline([("prep", prep_a), ("clf", LogisticRegression(max_iter=400, class_weight="balanced"))])
    lr_a.fit(train_df[cat_cols + sched_num], y_train)
    results.append(eval_metrics("Model A: Logistic Regression", y_test, lr_a.predict_proba(test_df[cat_cols + sched_num])[:, 1]))

    rf_a = Pipeline([("prep", prep_a), ("clf", RandomForestClassifier(n_estimators=80, max_depth=12, n_jobs=-1, random_state=42))])
    rf_a.fit(train_df[cat_cols + sched_num], y_train)
    results.append(eval_metrics("Model A: Random Forest", y_test, rf_a.predict_proba(test_df[cat_cols + sched_num])[:, 1]))

    xgb_a = Pipeline([("prep", prep_a), ("clf", XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.1, eval_metric="logloss", random_state=42, n_jobs=-1))])
    xgb_a.fit(train_df[cat_cols + sched_num], y_train)
    prob_a_raw = xgb_a.predict_proba(test_df[cat_cols + sched_num])[:, 1]
    results.append(eval_metrics("Model A: XGBoost (Schedule-Only)", y_test, prob_a_raw))

    iso_a = IsotonicRegression(out_of_bounds="clip")
    iso_a.fit(xgb_a.predict_proba(val_df[cat_cols + sched_num])[:, 1], y_val)
    results.append(eval_metrics("Model A: XGBoost (Calibrated)", y_test, iso_a.transform(prob_a_raw)))

    # Model B: Retrospective Operational (30-min pre-departure cutoff)
    prep_b = ColumnTransformer([
        ("num", StandardScaler(), ops_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=35), cat_cols),
    ])
    xgb_b = Pipeline([("prep", prep_b), ("clf", XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.1, eval_metric="logloss", random_state=42, n_jobs=-1))])
    xgb_b.fit(train_df[cat_cols + ops_num], y_train)
    prob_b_raw = xgb_b.predict_proba(test_df[cat_cols + ops_num])[:, 1]
    results.append(eval_metrics("Model B: XGBoost (Retrospective Raw)", y_test, prob_b_raw))

    iso_b = IsotonicRegression(out_of_bounds="clip")
    iso_b.fit(xgb_b.predict_proba(val_df[cat_cols + ops_num])[:, 1], y_val)
    prob_b_cal = iso_b.transform(prob_b_raw)
    results.append(eval_metrics("Model B: XGBoost (Retrospective Calibrated)", y_test, prob_b_cal))

    out = {
        "target": "IS_DELAYED_15 (Arrival Delay >= 15 min)",
        "split": "Train: Jan 1-Feb 21 | Cal/Val: Feb 22-28 | Test: Mar 1-31",
        "model_b_cutoff": "30 min before SCHEDULED_DEP_UTC (retrospective tail assignment)",
        "models": results,
    }
    with open(REPORTS_DIR / "ml_v2_metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    with open(MODELS_DIR / "model_a_schedule.pkl", "wb") as f:
        pickle.dump({"model": xgb_a, "calibrator": iso_a, "route_rate_map": route_rate_map, "global_mean": global_mean}, f)

    with open(MODELS_DIR / "model_b_operational.pkl", "wb") as f:
        pickle.dump({"model": xgb_b, "calibrator": iso_b, "route_rate_map": route_rate_map, "global_mean": global_mean}, f)

    print("ML V2 complete. Key results:")
    for r in results:
        print(f"  {r['model']}: ROC-AUC={r['roc_auc']}, PR-AUC={r['pr_auc_avg_precision']}, Brier={r['brier_score']}")


if __name__ == "__main__":
    run_ml_v2()
