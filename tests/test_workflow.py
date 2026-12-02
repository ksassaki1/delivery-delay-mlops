import json
import subprocess
import sys

import pandas as pd


def test_pipeline_with_small_sample(tmp_path):
    work_dir = tmp_path / "sample"
    process = subprocess.run([
        sys.executable, "-m", "delivery_delay", "--work-dir", str(work_dir), "pipeline",
        "--orders", "4200", "--start", "2025-04-08", "--end", "2025-06-09",
    ], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
    assert process.returncode == 0, process.stdout + process.stderr

    metrics = json.loads((work_dir / "backtest.json").read_text(encoding="utf-8"))
    assert set(metrics["test"]) == {"logistic_regression", "xgboost", "least_promise_slack"}
    selected = metrics["selected_model"]
    result = metrics["test"][selected]
    assert 0 < result["captured_delays"] <= result["total_delays"]
    assert result["total_delays"] == metrics["test"]["least_promise_slack"]["total_delays"]
    daily = pd.read_csv(work_dir / "backtest_daily.csv")
    model_test = daily.loc[(daily["split"] == "test") & (daily["method"] == selected)]
    assert (model_test["reviewed"] <= 50).all()
    assert (model_test["orders"] > 50).any()
    assert model_test["captured_delays"].sum() == result["captured_delays"]

    csv = pd.read_csv(work_dir / "priorities_2025-06-08.csv")
    scored_day = model_test.loc[model_test["order_date"] == "2025-06-08"].iloc[0]
    assert len(csv) == scored_day["reviewed"]
    assert csv["order_id"].is_unique
    assert csv["rank"].tolist() == list(range(1, len(csv) + 1))
    assert csv["delay_probability"].between(0, 1).all()
    assert csv["delay_probability"].is_monotonic_decreasing
    assert csv["shap_feature"].notna().all()
    assert {"is_late", "delivered_at"}.isdisjoint(csv.columns)
    labels = pd.read_parquet(work_dir / "features.parquet", columns=["order_id", "is_late"]).set_index("order_id")
    assert labels.loc[csv["order_id"], "is_late"].sum() == scored_day["captured_delays"]
    assert (work_dir / "mlflow.db").is_file()
    assert len(list((work_dir / "mlartifacts").rglob("summary.png"))) == 2
