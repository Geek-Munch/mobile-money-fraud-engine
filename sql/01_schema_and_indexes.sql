CREATE SCHEMA IF NOT EXISTS mobile_money;

CREATE TABLE IF NOT EXISTS mobile_money.dim_accounts (
    account_id VARCHAR(20) PRIMARY KEY,
    account_type VARCHAR(15) NOT NULL CHECK (account_type IN ('CUSTOMER', 'AGENT', 'MERCHANT')),
    region VARCHAR(50) NOT NULL,
    kyc_tier INT NOT NULL CHECK (kyc_tier IN (1, 2, 3)),
    created_at TIMESTAMP NOT NULL,
    avg_monthly_volume NUMERIC(12, 2) NOT NULL CHECK (avg_monthly_volume >= 0)
);

CREATE TABLE IF NOT EXISTS mobile_money.fact_transactions (
    tx_id VARCHAR(32) PRIMARY KEY,
    tx_timestamp TIMESTAMP NOT NULL,
    tx_type VARCHAR(20) NOT NULL CHECK (tx_type IN ('CASH_IN', 'CASH_OUT', 'P2P_TRANSFER', 'PAYBILL', 'TILL')),
    sender_id VARCHAR(20) NOT NULL REFERENCES mobile_money.dim_accounts(account_id),
    receiver_id VARCHAR(20) NOT NULL REFERENCES mobile_money.dim_accounts(account_id),
    amount NUMERIC(12, 2) NOT NULL CHECK (amount > 0),
    sender_old_balance NUMERIC(12, 2) NOT NULL CHECK (sender_old_balance >= 0),
    sender_new_balance NUMERIC(12, 2) NOT NULL CHECK (sender_new_balance >= 0),
    device_id VARCHAR(36) NOT NULL,
    is_fraud BOOLEAN NOT NULL DEFAULT FALSE,
    fraud_typology VARCHAR(30) NOT NULL DEFAULT 'NONE'
);

CREATE TABLE IF NOT EXISTS mobile_money.fact_fraud_scores (
    tx_id VARCHAR(32) PRIMARY KEY REFERENCES mobile_money.fact_transactions(tx_id) ON DELETE CASCADE,
    fraud_probability NUMERIC(5, 4) NOT NULL CHECK (fraud_probability >= 0 AND fraud_probability <= 1),
    risk_tier VARCHAR(10) NOT NULL CHECK (risk_tier IN ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW')),
    primary_trigger VARCHAR(50) NOT NULL,
    scored_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_tx_sender_time ON mobile_money.fact_transactions(sender_id, tx_timestamp);
CREATE INDEX IF NOT EXISTS idx_tx_receiver_time ON mobile_money.fact_transactions(receiver_id, tx_timestamp);
CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON mobile_money.fact_transactions(tx_timestamp);