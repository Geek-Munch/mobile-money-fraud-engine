import os
import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
import xgboost as xgb

DB_HOST = os.getenv("PGHOST", "localhost")
DB_PORT = int(os.getenv("PGPORT", "5432"))
DB_NAME = os.getenv("PGDATABASE", "fintech_db")
DB_USER = os.getenv("PGUSER", "fintech_user")
DB_PASSWORD = os.getenv("PGPASSWORD", "")

FEATURE_COLS = [
    "amount",
    "balance_drain_ratio",
    "is_off_hours",
    "sender_tx_count_1h",
    "sender_spend_1h",
    "sender_tx_count_24h",
    "sender_spend_24h",
    "receiver_tx_count_1h",
    "is_new_device",
    "mins_since_last_tx",
    "sender_kyc_tier",
    "sender_avg_monthly_volume",
    "sender_tenure_days",
    "amount_to_monthly_avg_ratio",
]


def load_features_from_pg() -> pd.DataFrame:
    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    try:
        query = "SELECT * FROM mobile_money.vw_ml_features ORDER BY tx_timestamp, tx_id;"
        df = pd.read_sql(query, conn)
    finally:
        conn.close()

    df["tx_timestamp"] = pd.to_datetime(df["tx_timestamp"])
    df[FEATURE_COLS] = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df["is_fraud"] = df["is_fraud"].astype(int)
    return df


def find_best_threshold_by_net_savings(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    fp_cost_ksh: float = 150.0,
) -> tuple[float, float]:
    thresholds = np.linspace(0.10, 0.95, 86)
    best_thresh = 0.50
    best_net_savings = -float("inf")

    for t in thresholds:
        preds = probs >= t
        tp_mask = (y_true == 1) & preds
        fp_mask = (y_true == 0) & preds

        fraud_saved = float(amounts[tp_mask].sum())
        false_alarm_cost = float(fp_mask.sum()) * fp_cost_ksh
        net_savings = fraud_saved - false_alarm_cost

        if net_savings > best_net_savings:
            best_net_savings = net_savings
            best_thresh = float(t)

    return round(best_thresh, 4), round(best_net_savings, 2)


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.85:
        return "CRITICAL"
    if prob >= 0.65:
        return "HIGH"
    if prob >= 0.35:
        return "MEDIUM"
    return "LOW"


def infer_primary_trigger(row: pd.Series) -> str:
    if row["is_new_device"] == 1 and row["balance_drain_ratio"] >= 0.85:
        return "NEW_DEVICE_BALANCE_DRAIN"
    if row["receiver_tx_count_1h"] >= 12:
        return "RECEIVER_VELOCITY_SPIKE"
    if row["sender_tx_count_1h"] >= 3 and 60000 <= row["amount"] <= 70000:
        return "STRUCTURING_BURST"
    if row["is_off_hours"] == 1 and row["balance_drain_ratio"] >= 0.70:
        return "OFF_HOURS_DRAIN"
    if row["amount_to_monthly_avg_ratio"] >= 2.0:
        return "MONTHLY_VOLUME_ANOMALY"
    return "COMPOSITE_RISK_SCORE"


def save_scores_to_pg(scored_df: pd.DataFrame) -> None:
    records = list(
        zip(
            scored_df["tx_id"],
            scored_df["fraud_probability"].round(4),
            scored_df["risk_tier"],
            scored_df["primary_trigger"],
        )
    )

    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE mobile_money.fact_fraud_scores;")
                execute_values(
                    cur,
                    """
                    INSERT INTO mobile_money.fact_fraud_scores
                        (tx_id, fraud_probability, risk_tier, primary_trigger)
                    VALUES %s
                    """,
                    records,
                    page_size=2000,
                )
    finally:
        conn.close()


def main() -> None:
    print("Loading engineered features from mobile_money.vw_ml_features...")
    df = load_features_from_pg()
    print(f"Loaded {len(df):,} rows | Fraud rate: {df['is_fraud'].mean() * 100:.2f}%")

    # Chronological 80/20 split to prevent temporal leakage
    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    pos_count = max(1, int((train_df["is_fraud"] == 1).sum()))
    neg_count = int((train_df["is_fraud"] == 0).sum())
    scale_pos_weight = neg_count / pos_count

    model = xgb.XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )

    print("Training XGBoost fraud classifier...")
    model.fit(train_df[FEATURE_COLS], train_df["is_fraud"])

    # Score full dataset for operational triage & test metrics for evaluation
    df["fraud_probability"] = model.predict_proba(df[FEATURE_COLS])[:, 1]
    test_probs = df.loc[test_df.index, "fraud_probability"].to_numpy()
    test_y = test_df["is_fraud"].to_numpy()
    test_amounts = test_df["amount"].to_numpy()

    roc_auc = roc_auc_score(test_y, test_probs)
    pr_auc = average_precision_score(test_y, test_probs)
    best_thresh, best_savings = find_best_threshold_by_net_savings(test_y, test_probs, test_amounts)
    test_preds = (test_probs >= best_thresh).astype(int)

    print(f"\n--- Test Set Evaluation (n={len(test_df):,}) ---")
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC (Average Precision): {pr_auc:.4f}")
    print(f"Optimal Threshold (Net KSh): {best_thresh:.4f} | Est. Test Net Savings: KSh {best_savings:,.2f}")
    print("\nClassification Report at Optimal Threshold:")
    print(classification_report(test_y, test_preds, digits=4))

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("Top Feature Importances:")
    print(importances.head(8).round(4))

    df["risk_tier"] = df["fraud_probability"].apply(assign_risk_tier)
    df["primary_trigger"] = df.apply(infer_primary_trigger, axis=1)

    print("\nWriting scores to mobile_money.fact_fraud_scores...")
    save_scores_to_pg(df)
    print(f"Successfully stored {len(df):,} risk scores.")
    print(df["risk_tier"].value_counts())


if __name__ == "__main__":
    main()