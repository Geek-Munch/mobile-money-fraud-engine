CREATE OR REPLACE VIEW mobile_money.vw_ml_features AS
WITH tx_windowed AS (
    SELECT
        t.tx_id,
        t.tx_timestamp,
        t.tx_type,
        t.sender_id,
        t.receiver_id,
        t.amount,
        t.sender_old_balance,
        t.sender_new_balance,
        t.device_id,
        t.is_fraud,
        t.fraud_typology,

        -- 1. Balance drain ratio on the current transaction
        ROUND((t.amount / NULLIF(t.sender_old_balance, 0))::NUMERIC, 4) AS balance_drain_ratio,

        -- 2. Off-hours indicator (midnight through 4:59 AM)
        CASE
            WHEN EXTRACT(HOUR FROM t.tx_timestamp) BETWEEN 0 AND 4 THEN 1
            ELSE 0
        END AS is_off_hours,

        -- 3. Rolling 1-hour transaction count and spend per sender
        COUNT(*) OVER (
            PARTITION BY t.sender_id
            ORDER BY t.tx_timestamp
            RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND CURRENT ROW
        ) AS sender_tx_count_1h,

        ROUND(
            SUM(t.amount) OVER (
                PARTITION BY t.sender_id
                ORDER BY t.tx_timestamp
                RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND CURRENT ROW
            )::NUMERIC,
            2
        ) AS sender_spend_1h,

        -- 4. Rolling 24-hour transaction count and cumulative spend per sender
        COUNT(*) OVER (
            PARTITION BY t.sender_id
            ORDER BY t.tx_timestamp
            RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND CURRENT ROW
        ) AS sender_tx_count_24h,

        ROUND(
            SUM(t.amount) OVER (
                PARTITION BY t.sender_id
                ORDER BY t.tx_timestamp
                RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND CURRENT ROW
            )::NUMERIC,
            2
        ) AS sender_spend_24h,

        -- 5. Rolling 1-hour incoming transaction count per receiver (helps flag agent collusion spikes)
        COUNT(*) OVER (
            PARTITION BY t.receiver_id
            ORDER BY t.tx_timestamp
            RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND CURRENT ROW
        ) AS receiver_tx_count_1h,

        -- 6. Device switch flag compared to the sender's prior transaction
        CASE
            WHEN LAG(t.device_id) OVER (PARTITION BY t.sender_id ORDER BY t.tx_timestamp, t.tx_id) IS NULL THEN 0
            WHEN t.device_id <> LAG(t.device_id) OVER (PARTITION BY t.sender_id ORDER BY t.tx_timestamp, t.tx_id) THEN 1
            ELSE 0
        END AS is_new_device,

        -- 7. Minutes elapsed since the sender's previous transaction (0 if first transaction)
        COALESCE(
            ROUND(
                (
                    EXTRACT(EPOCH FROM (
                        t.tx_timestamp - LAG(t.tx_timestamp) OVER (
                            PARTITION BY t.sender_id
                            ORDER BY t.tx_timestamp, t.tx_id
                        )
                    )) / 60.0
                )::NUMERIC,
                2
            ),
            0.00
        ) AS mins_since_last_tx

    FROM mobile_money.fact_transactions t
)
SELECT
    w.tx_id,
    w.tx_timestamp,
    w.tx_type,
    w.sender_id,
    w.receiver_id,
    w.amount,
    w.sender_old_balance,
    w.sender_new_balance,
    w.device_id,
    w.is_fraud,
    w.fraud_typology,

    -- Engineered behavioral & velocity features
    w.balance_drain_ratio,
    w.is_off_hours,
    w.sender_tx_count_1h,
    w.sender_spend_1h,
    w.sender_tx_count_24h,
    w.sender_spend_24h,
    w.receiver_tx_count_1h,
    w.is_new_device,
    w.mins_since_last_tx,

    -- Account baseline features
    a.account_type AS sender_account_type,
    a.region AS sender_region,
    a.kyc_tier AS sender_kyc_tier,
    a.avg_monthly_volume AS sender_avg_monthly_volume,
    GREATEST(0, ROUND(EXTRACT(EPOCH FROM (w.tx_timestamp - a.created_at)) / 86400.0))::INT AS sender_tenure_days,
    ROUND((w.amount / NULLIF(a.avg_monthly_volume, 0))::NUMERIC, 4) AS amount_to_monthly_avg_ratio

FROM tx_windowed w
JOIN mobile_money.dim_accounts a
    ON w.sender_id = a.account_id;