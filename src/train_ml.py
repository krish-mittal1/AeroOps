import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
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

DATA_PATH = Path("data/processed/flights_q1_clean.parquet")
REPORTS_DIR = Path("reports")
MODELS_DIR = Path("models")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(name: str, y_true, y_pred, y_prob) -> dict:
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def train_and_evaluate():
    df = pd.read_parquet(DATA_PATH)
    df["DEP_HOUR"] = df["SCHEDULED_DEP_DT"].dt.hour

    # Strictly pre-departure features (no data leakage)
    cat_cols = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
    num_cols = ["MONTH", "DAY_OF_WEEK", "DEP_HOUR", "DISTANCE", "SCHEDULED_TIME"]
    features = cat_cols + num_cols

    df_model = df[features + ["IS_DELAYED_15"]].dropna().copy()

    # Chronological split: Train = Jan & Feb, Test = March
    train_df = df_model[df_model["MONTH"].isin([1, 2])]
    test_df = df_model[df_model["MONTH"] == 3]

    # Sample train/test if huge so training + SHAP completes fast on laptop
    if len(train_df) > 250000:
        train_df = train_df.sample(n=250000, random_state=42)
    if len(test_df) > 100000:
        test_df = test_df.sample(n=100000, random_state=42)

    X_train, y_train = train_df[features], train_df["IS_DELAYED_15"]
    X_test, y_test = test_df[features], test_df["IS_DELAYED_15"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=40), cat_cols),
        ]
    )

    results = []

    # 1. Majority-Class Baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    results.append(
        evaluate_model(
            "Majority Baseline",
            y_test,
            dummy.predict(X_test),
            dummy.predict_proba(X_test)[:, 1],
        )
    )

    # 2. Logistic Regression
    lr_pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    results.append(
        evaluate_model(
            "Logistic Regression (Balanced)",
            y_test,
            lr_pipe.predict(X_test),
            lr_pipe.predict_proba(X_test)[:, 1],
        )
    )

    # 3. XGBoost
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    xgb_pipe = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=6,
                    learning_rate=0.1,
                    scale_pos_weight=pos_weight,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_pipe.fit(X_train, y_train)
    results.append(
        evaluate_model(
            "XGBoost (Weighted)",
            y_test,
            xgb_pipe.predict(X_test),
            xgb_pipe.predict_proba(X_test)[:, 1],
        )
    )

    # SHAP explainability on 1,000 test samples
    X_test_sample = X_test.iloc[:1000]
    X_test_trans = xgb_pipe.named_steps["prep"].transform(X_test_sample)
    if hasattr(X_test_trans, "toarray"):
        X_test_trans = X_test_trans.toarray()

    feature_names = xgb_pipe.named_steps["prep"].get_feature_names_out()
    explainer = shap.TreeExplainer(xgb_pipe.named_steps["clf"])
    shap_vals = explainer.shap_values(X_test_trans)

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:10]
    top_features = [
        {"feature": str(feature_names[i]), "mean_abs_shap": round(float(mean_abs_shap[i]), 4)}
        for i in top_idx
    ]

    output = {
        "split": "Chronological (Train: Jan-Feb, Test: Mar)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "models": results,
        "top_10_shap_features": top_features,
    }

    with open(REPORTS_DIR / "ml_metrics.json", "w") as f:
        json.dump(output, f, indent=2)

    with open(MODELS_DIR / "xgb_delay_model.pkl", "wb") as f:
        pickle.dump(xgb_pipe, f)

    print("ML training complete. Saved reports/ml_metrics.json and models/xgb_delay_model.pkl")
    for r in results:
        print(r)


if __name__ == "__main__":
    train_and_evaluate()
