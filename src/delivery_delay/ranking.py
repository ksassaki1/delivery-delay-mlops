import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def top_orders(orders: pd.DataFrame, scores: np.ndarray, limit: int) -> pd.DataFrame:
    ranked = orders.assign(priority_score=scores).sort_values(
        ["order_date", "priority_score", "confirmed_at", "order_id"],
        ascending=[True, False, True, True],
    )
    ranked["rank"] = ranked.groupby("order_date", sort=False).cumcount() + 1
    return ranked.loc[ranked["rank"] <= limit].copy()


def ranking_metrics(orders: pd.DataFrame, scores: np.ndarray, limit: int) -> tuple[dict, pd.DataFrame]:
    selected = top_orders(orders, scores, limit)
    population = orders.groupby("order_date")["is_late"].agg(orders="size", total_delays="sum")
    review = selected.groupby("order_date")["is_late"].agg(reviewed="size", captured_delays="sum")
    daily = population.join(review).reset_index()
    daily["recall_at_k"] = daily["captured_delays"] / daily["total_delays"].replace(0, np.nan)
    daily["precision_at_k"] = daily["captured_delays"] / daily["reviewed"]

    captured = int(daily["captured_delays"].sum())
    total = int(daily["total_delays"].sum())
    reviewed = int(daily["reviewed"].sum())
    return {
        "days": len(daily),
        "orders": len(orders),
        "reviewed": reviewed,
        "total_delays": total,
        "captured_delays": captured,
        "recall_at_k": captured / total,
        "precision_at_k": captured / reviewed,
        "captured_per_day": captured / len(daily),
        "average_precision": float(average_precision_score(orders["is_late"], scores)),
        "roc_auc": float(roc_auc_score(orders["is_late"], scores)),
    }, daily
