import json
from datetime import date
from pathlib import Path

import mlflow.sklearn
import numpy as np

from .config import MODEL_FEATURES
from .explain import explain
from .features import feature_frame
from .ranking import top_orders
from .storage import atomic_output
from .tracking import configure_tracking

CSV_COLUMNS = [
    "order_date", "rank", "order_id", "confirmed_at", "promised_at", "route_id", "carrier_id",
    "service_level", "delay_probability", "shap_feature", "shap_log_odds", "model", "model_run_id",
]


def export_priorities(work_dir: Path, orders_path: Path, scoring_date: date) -> tuple[Path, int]:
    manifest = json.loads((work_dir / "model.json").read_text(encoding="utf-8"))
    available = date.fromisoformat(manifest["available_from"])
    if scoring_date < available:
        raise ValueError(f"O modelo está disponível a partir de {available}. A data solicitada foi {scoring_date}.")

    orders = feature_frame(orders_path, scoring_date)
    if orders.empty:
        priorities = orders.reindex(columns=CSV_COLUMNS)
    else:
        configure_tracking(work_dir)
        model = mlflow.sklearn.load_model(manifest["model_uri"])
        scores = model.predict_proba(orders[MODEL_FEATURES])[:, 1]
        priorities = top_orders(orders, scores, manifest["daily_review_limit"])
        explanation = explain(model, priorities[MODEL_FEATURES], manifest["shap_background"])
        main_feature = np.abs(explanation.values).argmax(axis=1)
        priorities["shap_feature"] = np.asarray(explanation.feature_names)[main_feature]
        priorities["shap_log_odds"] = explanation.values[np.arange(len(priorities)), main_feature]
        priorities["delay_probability"] = priorities["priority_score"]
        priorities["model"] = manifest["model_name"]
        priorities["model_run_id"] = manifest["run_id"]
        priorities = priorities[CSV_COLUMNS]

    path = work_dir / f"priorities_{scoring_date.isoformat()}.csv"
    with atomic_output(path) as output:
        priorities.to_csv(output, index=False)
    return path, len(priorities)
