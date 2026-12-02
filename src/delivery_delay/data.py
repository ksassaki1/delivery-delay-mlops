from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BUSINESS_TIMEZONE, DEFAULT_END, DEFAULT_ORDER_COUNT, DEFAULT_SEED, DEFAULT_START
from .storage import atomic_output

ROUTES = np.array(["SP-CAMPINAS", "SP-RIO", "SP-CURITIBA", "SP-BH", "SP-VITORIA", "SP-RECIFE", "SP-SALVADOR", "SP-BRASILIA"])
CARRIERS = np.array(["EXPRESSA", "REGIONAL", "NACIONAL", "ROTA_LOG"])


def synthetic_orders(
    order_count: int = DEFAULT_ORDER_COUNT,
    start: date = DEFAULT_START,
    end: date = DEFAULT_END,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    if order_count < 1 or end <= start or seed < 0:
        raise ValueError("Use uma quantidade positiva, início anterior ao fim e semente não negativa.")

    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, inclusive="left", freq="D")
    day_numbers = np.arange(len(days))
    weekday_load = np.array([1.12, 1.04, 1.03, 1.00, 1.14, 0.75, 0.65])[days.dayofweek]
    promotion = np.isin(day_numbers % 31, [9, 10, 11])
    season = 1 + 0.12 * np.sin(day_numbers * 2 * np.pi / 61) + 0.001 * day_numbers
    demand = weekday_load * season * np.where(promotion, 1.65, 1.0)
    order_day = rng.choice(len(days), size=order_count, p=demand / demand.sum())
    day_volume = np.bincount(order_day, minlength=len(days))

    peak_hour = np.where(rng.random(order_count) < 0.57, 11.0, 18.0)
    purchase_time = rng.normal(peak_hour, 2.4)
    purchase_time = np.where(rng.random(order_count) < 0.10, rng.uniform(0, 24, order_count), purchase_time)
    seconds = np.clip(purchase_time * 3600, 0, 86_399).astype(int)
    local_times = days[order_day] + pd.to_timedelta(seconds, unit="s")
    confirmed_at = local_times.tz_localize(
        BUSINESS_TIMEZONE, ambiguous=False, nonexistent="shift_forward"
    ).tz_convert("UTC")

    route = rng.choice(len(ROUTES), size=order_count, p=[0.20, 0.19, 0.13, 0.13, 0.07, 0.08, 0.09, 0.11])
    carrier_mix = np.array([
        [0.28, 0.49, 0.16, 0.07],
        [0.23, 0.21, 0.38, 0.18],
        [0.24, 0.34, 0.30, 0.12],
        [0.24, 0.32, 0.30, 0.14],
        [0.17, 0.31, 0.32, 0.20],
        [0.12, 0.14, 0.45, 0.29],
        [0.16, 0.17, 0.42, 0.25],
        [0.19, 0.18, 0.41, 0.22],
    ])
    carrier_cutoffs = carrier_mix.cumsum(axis=1)[route, :-1]
    carrier = (rng.random((order_count, 1)) >= carrier_cutoffs).sum(axis=1)
    express = rng.random(order_count) < 0.23
    item_count = 1 + np.minimum(rng.poisson(1.4, order_count), 11)
    standard_hours = np.array([24, 42, 46, 48, 58, 82, 74, 64])[route]
    planned_hours = np.rint(standard_hours * np.where(express, 0.78, 1.0)).astype(int)
    slack = np.clip(np.rint(rng.normal(18 - 4 * express, 8, order_count)), -5, 45).astype(int)
    promised_hours = planned_hours + slack

    # Incidentes em dias consecutivos criam mudanças no histórico da transportadora.
    incident_start = rng.random((len(days) + 3, len(CARRIERS))) < 0.038
    incident = incident_start[3:] | incident_start[2:-1] | incident_start[1:-2] | incident_start[:-3]
    carrier_effect = np.array([-3, 0, 3, 6])[carrier]
    route_carrier_effect = np.array([
        [0, -3, 3, 5], [0, 2, 0, 2], [1, -1, 0, 7], [2, 0, -1, 2],
        [0, 9, 3, 1], [2, 12, 0, 9], [1, 7, 0, 6], [0, 7, 0, -3],
    ])[route, carrier]
    excess_volume = np.maximum(day_volume[order_day] / (order_count / len(days)) - 1, 0)
    backlog = 11 * excess_volume + 11 * incident[order_day, carrier]
    weekend = days.dayofweek.to_numpy()[order_day] >= 5
    random_setback = (rng.random(order_count) < 0.045) * rng.uniform(16, 40, order_count)
    actual_hours = (
        planned_hours + carrier_effect + route_carrier_effect + backlog
        + 4 * weekend + 2 * (item_count >= 4) + random_setback + rng.normal(0, 9, order_count)
    )
    actual_seconds = np.rint(np.clip(actual_hours, 2, 9 * 24) * 3600).astype(int)

    orders = pd.DataFrame({
        "confirmed_at": confirmed_at,
        "promised_at": confirmed_at + pd.to_timedelta(promised_hours, unit="h"),
        "delivered_at": confirmed_at + pd.to_timedelta(actual_seconds, unit="s"),
        "route_id": ROUTES[route],
        "carrier_id": CARRIERS[carrier],
        "service_level": np.where(express, "EXPRESSO", "PADRAO"),
        "item_count": item_count,
        "planned_transit_hours": planned_hours,
    }).sort_values("confirmed_at", kind="stable", ignore_index=True)
    orders.insert(0, "order_id", [f"PED-{number:07d}" for number in range(1, order_count + 1)])
    return orders


def generate_orders(path: Path, order_count: int, start: date, end: date, seed: int) -> int:
    orders = synthetic_orders(order_count, start, end, seed)
    with atomic_output(path) as output:
        orders.to_parquet(output, index=False, coerce_timestamps="us")
    return len(orders)
