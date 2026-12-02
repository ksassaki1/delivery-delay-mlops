WITH events AS (
    SELECT
        order_id, confirmed_at, promised_at, route_id, carrier_id,
        service_level, item_count, planned_transit_hours,
        unix_micros(confirmed_at) AS event_us,
        1 AS is_confirmation, 0 AS is_delivery, 0 AS is_late_delivery
    FROM {orders}

    UNION ALL

    SELECT
        order_id, NULL, NULL, route_id, carrier_id,
        NULL, NULL, NULL,
        unix_micros(delivered_at),
        0, 1, CAST(delivered_at > promised_at AS INT)
    FROM {orders}
    WHERE delivered_at > confirmed_at
), history AS (
    SELECT
        *,
        SUM(is_delivery) OVER route_deliveries AS route_deliveries_30d,
        SUM(is_late_delivery) OVER route_deliveries AS route_late_30d,
        SUM(is_delivery) OVER carrier_deliveries AS carrier_deliveries_30d,
        SUM(is_late_delivery) OVER carrier_deliveries AS carrier_late_30d,
        SUM(is_confirmation) OVER route_volume AS route_confirmations_24h,
        SUM(is_confirmation) OVER carrier_volume AS carrier_confirmations_24h
    FROM events
    -- Os limites superiores excluem eventos no mesmo microssegundo da confirmação.
    WINDOW
        route_deliveries AS (
            PARTITION BY route_id ORDER BY event_us
            RANGE BETWEEN 2592000000000 PRECEDING AND 1 PRECEDING
        ),
        carrier_deliveries AS (
            PARTITION BY carrier_id ORDER BY event_us
            RANGE BETWEEN 2592000000000 PRECEDING AND 1 PRECEDING
        ),
        route_volume AS (
            PARTITION BY route_id ORDER BY event_us
            RANGE BETWEEN 86400000000 PRECEDING AND 1 PRECEDING
        ),
        carrier_volume AS (
            PARTITION BY carrier_id ORDER BY event_us
            RANGE BETWEEN 86400000000 PRECEDING AND 1 PRECEDING
        )
), confirmations AS (
    SELECT *, from_utc_timestamp(confirmed_at, :business_timezone) AS confirmed_local
    FROM history
    WHERE is_confirmation = 1
)
SELECT
    order_id, confirmed_at, promised_at, route_id, carrier_id, service_level,
    item_count, planned_transit_hours,
    CAST(confirmed_local AS DATE) AS order_date,
    CAST((unix_micros(promised_at) - unix_micros(confirmed_at)) / 3600000000.0 AS DOUBLE)
        - planned_transit_hours AS promise_slack_hours,
    hour(confirmed_local) AS confirmation_hour,
    CAST(dayofweek(confirmed_local) IN (1, 7) AS INT) AS is_weekend,
    COALESCE(route_deliveries_30d, 0) AS route_deliveries_30d,
    COALESCE(carrier_deliveries_30d, 0) AS carrier_deliveries_30d,
    -- Prior fixo de 2 atrasos em 10 entregas para históricos pequenos ou vazios.
    CAST((COALESCE(route_late_30d, 0) + 2.0) / (COALESCE(route_deliveries_30d, 0) + 10.0) AS DOUBLE)
        AS route_delay_rate_30d,
    CAST((COALESCE(carrier_late_30d, 0) + 2.0) / (COALESCE(carrier_deliveries_30d, 0) + 10.0) AS DOUBLE)
        AS carrier_delay_rate_30d,
    COALESCE(route_confirmations_24h, 0) AS route_confirmations_24h,
    COALESCE(carrier_confirmations_24h, 0) AS carrier_confirmations_24h
FROM confirmations
