from datetime import date

import numpy as np
import pandas as pd
import pytest

from delivery_delay.config import business_midnight
from delivery_delay.data import synthetic_orders
from delivery_delay.ranking import ranking_metrics, top_orders
from delivery_delay.training import temporal_splits


def test_synthetic_orders_are_reproducible():
    orders = synthetic_orders(1_000, seed=42)
    pd.testing.assert_frame_equal(orders, synthetic_orders(1_000, seed=42))
    assert orders["order_id"].is_unique
    assert orders["confirmed_at"].min() >= business_midnight(date(2025, 1, 1))
    assert orders["confirmed_at"].max() < business_midnight(date(2025, 7, 1))
    assert (orders["delivered_at"] > orders["confirmed_at"]).all()
    assert 0 < (orders["delivered_at"] > orders["promised_at"]).sum() < len(orders)


def test_rank_resets_each_day_and_uses_all_delays_as_denominator():
    orders = pd.DataFrame({
        "order_date": [date(2025, 6, 1)] * 3 + [date(2025, 6, 2), date(2025, 6, 3)],
        "confirmed_at": pd.to_datetime([
            "2025-06-01 08:00", "2025-06-01 08:00", "2025-06-01 09:00", "2025-06-02 08:00", "2025-06-03 08:00",
        ], utc=True),
        "order_id": ["B", "A", "C", "D", "E"],
        "is_late": [0, 1, 1, 1, 0],
    })
    scores = np.array([0.8, 0.8, 0.3, 0.9, 0.9])
    ranked = top_orders(orders, scores, 1)
    assert ranked["order_id"].tolist() == ["A", "D", "E"]
    assert ranked["rank"].tolist() == [1, 1, 1]
    metrics, daily = ranking_metrics(orders, scores, 1)
    assert metrics["captured_delays"] == 2
    assert metrics["total_delays"] == 3
    assert metrics["recall_at_k"] == pytest.approx(2 / 3)
    assert metrics["precision_at_k"] == pytest.approx(2 / 3)
    assert daily["recall_at_k"].iloc[:2].tolist() == [0.5, 1.0]
    assert pd.isna(daily["recall_at_k"].iloc[-1])


def test_temporal_split_rejects_labels_at_or_after_the_cutoff():
    order_dates = [date(2025, 4, 1), date(2025, 5, 1), date(2025, 6, 1)]
    features = pd.DataFrame({
        "order_date": [day for day in order_dates for _ in range(2)],
        "delivered_at": [business_midnight(day) + pd.Timedelta(days=2) for day in order_dates for _ in range(2)],
        "is_late": [0, 1] * 3,
    })
    cuts = (date(2025, 5, 1), date(2025, 6, 1), 10)
    assert [len(split) for split in temporal_splits(features, *cuts).values()] == [2, 2, 2]
    features.loc[1, "delivered_at"] = business_midnight(cuts[0])
    with pytest.raises(ValueError, match="indisponíveis"):
        temporal_splits(features, *cuts)
