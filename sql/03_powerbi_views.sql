CREATE OR REPLACE VIEW mobile_money.vw_fraud_dashboard AS
SELECT
    t.tx_id,
    t.tx_timestamp,
    DATE(t.tx_timestamp) AS tx_date,
    EXTRACT(HOUR FROM t.tx_timestamp)::INT AS tx_hour,
    t.tx_type,
    t.sender_id,
    t.receiver_id,
    t.amount,
    t.sender_old_balance,
    t.sender_new_balance,
    t.device_id,
    t.is_fraud,
    t.fraud_typology,
    a.account_type AS sender_account_type,
    a.region AS sender_region,
    a.kyc_tier AS sender_kyc_tier,
    a.avg_monthly_volume AS sender_avg_monthly_volume,
    COALESCE(s.fraud_probability, 0.0000)::NUMERIC(5, 4) AS fraud_probability,
    COALESCE(s.risk_tier, 'LOW') AS risk_tier,
    COALESCE(s.primary_trigger, 'NONE') AS primary_trigger
FROM mobile_money.fact_transactions t
JOIN mobile_money.dim_accounts a
    ON t.sender_id = a.account_id
LEFT JOIN mobile_money.fact_fraud_scores s
    ON t.tx_id = s.tx_id;