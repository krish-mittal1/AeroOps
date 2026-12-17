import json
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from src.data_pipeline import parse_hhmm_datetime
from src.optimizer_v2 import solve_scenario
from app.main import app

client = TestClient(app)


def test_hhmm_midnight_2400_parsing():
    df = pd.DataFrame({
        "YEAR": [2015, 2015],
        "MONTH": [1, 1],
        "DAY": [31, 31],
        "SCHEDULED_DEPARTURE": [2355, 2400],
    })
    dt = parse_hhmm_datetime(df, "SCHEDULED_DEPARTURE")
    assert dt.iloc[0] == pd.Timestamp("2015-01-31 23:55:00")
    assert dt.iloc[1] == pd.Timestamp("2015-02-01 00:00:00")


def test_data_quality_report_exists():
    p = Path("reports/data_quality_report.json")
    assert p.exists()
    data = json.loads(p.read_text())
    assert data["operated_clean_rows"] == 1356814
    assert data["cancelled_flights_preserved"] == 43501


def test_ml_v2_beats_baseline():
    p = Path("reports/ml_v2_metrics.json")
    assert p.exists()
    data = json.loads(p.read_text())
    models = {m["model"]: m for m in data["models"]}
    assert models["Model A: XGBoost (Schedule-Only)"]["roc_auc"] > 0.60
    assert models["Model B: XGBoost (Retrospective Calibrated)"]["roc_auc"] > 0.75
    assert models["Model B: XGBoost (Retrospective Calibrated)"]["brier_score"] < models["Majority Baseline"]["brier_score"]


def test_or_benchmark_100_feasible():
    p = Path("reports/or_benchmark_100.json")
    assert p.exists()
    data = json.loads(p.read_text())
    assert data["total_scenarios"] == 100
    assert data["feasibility_rate_pct"] == 100.0
    assert data["mean_delay_reduction_min"] > 0


def test_or_infeasible_when_fewer_aircraft_than_flights():
    res = solve_scenario(
        n_aircraft=2,
        n_flights=3,
        ready_times=np.array([0.0, 10.0]),
        sched_deps=np.array([15.0, 30.0, 45.0]),
        priority_weights=np.array([1.0, 1.0, 1.0]),
        delay_cost_per_min=60.0,
        swap_penalty=500.0,
    )
    assert res["feasible"] is False


def test_excel_and_reliability_artifacts_exist():
    assert Path("reports/AeroOps_Analytics.xlsx").exists()
    assert Path("reports/reliability_diagram.png").exists()


def test_fastapi_endpoints_and_validation():
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "AeroOps Intelligence" in r_home.text

    r_metrics = client.get("/api/metrics")
    assert r_metrics.status_code == 200
    assert "eda" in r_metrics.json()

    r_bad = client.post("/api/predict", json={"AIRLINE": "AA"})
    assert r_bad.status_code == 422

    r_ok = client.post("/api/predict", json={
        "AIRLINE": "AA", "ORIGIN_AIRPORT": "ORD", "DESTINATION_AIRPORT": "DFW",
        "DEP_HOUR": 18, "DISTANCE": 802, "SCHEDULED_TIME": 145
    })
    assert r_ok.status_code == 200
    assert r_ok.json()["model_used"] == "Model A: XGBoost (Schedule-Only Calibrated)"
