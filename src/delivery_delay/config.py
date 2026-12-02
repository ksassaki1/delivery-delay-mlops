from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

BUSINESS_TIMEZONE = "America/Sao_Paulo"
DEFAULT_START = date(2025, 1, 1)
DEFAULT_END = date(2025, 7, 1)
DEFAULT_VALIDATION_START = date(2025, 5, 1)
DEFAULT_TEST_START = date(2025, 6, 1)
DEFAULT_LABEL_LAG_DAYS = 10
DEFAULT_ORDER_COUNT = 50_000
DEFAULT_SEED = 42
DAILY_REVIEW_LIMIT = 50

CATEGORICAL_FEATURES = ["route_id", "carrier_id", "service_level"]
NUMERIC_FEATURES = [
    "item_count",
    "planned_transit_hours",
    "promise_slack_hours",
    "confirmation_hour",
    "is_weekend",
    "route_deliveries_30d",
    "carrier_deliveries_30d",
    "route_delay_rate_30d",
    "carrier_delay_rate_30d",
    "route_confirmations_24h",
    "carrier_confirmations_24h",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def business_midnight(day: date) -> datetime:
    return datetime.combine(day, time.min, ZoneInfo(BUSINESS_TIMEZONE)).astimezone(UTC)
