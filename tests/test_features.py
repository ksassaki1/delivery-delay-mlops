from datetime import date

import pandas as pd
import pyarrow as pa
import pytest

from delivery_delay.features import local_spark, point_in_time_features


def test_point_in_time_history_and_daily_snapshot():
    orders = pd.DataFrame([
        ("old", "2025-04-30 06:00:00", "2025-05-01 02:00:00", "A", "X", 12),
        ("same_route_carrier", "2025-05-31 08:00:00", "2025-06-01 03:00:00", "A", "X", 12),
        ("same_route", "2025-05-31 09:00:00", "2025-05-31 23:00:00", "A", "Y", 12),
        ("same_carrier", "2025-05-31 10:00:00", "2025-06-01 02:00:00", "B", "X", 30),
        ("before", "2025-06-01 02:59:59", None, "A", "X", 12),
        ("tie", "2025-06-01 03:00:00", "2025-06-02 04:00:00", "A", "X", 12),
        ("after", "2025-06-01 03:00:00.000001", None, "A", "X", 12),
        ("future", "2025-06-02 03:00:00", "2025-06-02 09:00:00", "A", "X", 12),
    ], columns=["order_id", "confirmed_at", "delivered_at", "route_id", "carrier_id", "promise_hours"])
    for column in ("confirmed_at", "delivered_at"):
        orders[column] = pd.to_datetime(orders[column], format="mixed", utc=True).astype("datetime64[us, UTC]")
    promised = orders["confirmed_at"] + pd.to_timedelta(orders.pop("promise_hours"), unit="h")
    orders["promised_at"] = promised.astype("datetime64[us, UTC]")
    orders = orders.assign(service_level="PADRAO", item_count=2, planned_transit_hours=10)
    scoring_date = date(2025, 6, 1)

    with local_spark() as spark:
        source = spark.createDataFrame(pa.Table.from_pandas(orders, preserve_index=False))
        full = point_in_time_features(source).toPandas().set_index("order_id")

        daily = point_in_time_features(source, scoring_date).toPandas().set_index("order_id")
        snapshot = orders.loc[orders["order_id"] != "future"].copy()
        snapshot.loc[snapshot["order_id"] == "tie", "delivered_at"] = pd.NaT
        snapshot_source = spark.createDataFrame(pa.Table.from_pandas(snapshot, preserve_index=False))
        as_of = point_in_time_features(snapshot_source, scoring_date).toPandas().set_index("order_id")

    assert full.loc["old", "route_delay_rate_30d"] == pytest.approx(0.2)
    assert full.loc["before", "order_date"] == date(2025, 5, 31)
    assert full.loc["tie", "confirmation_hour"] == 0
    assert full.loc["tie", "promise_slack_hours"] == 2
    assert full.loc["tie", "carrier_deliveries_30d"] == 1
    assert full.loc["tie", "carrier_delay_rate_30d"] == pytest.approx(2 / 11)
    assert full.loc["tie", "route_delay_rate_30d"] == pytest.approx(3 / 11)
    assert full.loc["after", "route_deliveries_30d"] == 2
    assert full.loc["after", "route_delay_rate_30d"] == pytest.approx(4 / 12)
    assert full.loc["after", "carrier_deliveries_30d"] == 2
    assert full.loc["after", "carrier_delay_rate_30d"] == pytest.approx(3 / 12)
    assert full.loc["tie", "route_confirmations_24h"] == 3
    assert full.loc["after", "route_confirmations_24h"] == 4
    assert set(daily.index) == {"tie", "after"}
    assert {"delivered_at", "is_late"}.isdisjoint(daily.columns)
    pd.testing.assert_frame_equal(daily.sort_index(), full.loc[daily.index].sort_index())
    pd.testing.assert_frame_equal(daily.sort_index(), as_of.sort_index())
