import os
import numpy as np
import pandas as pd
import psycopg2
from sklearn.metrics import precision_score, recall_score, f1_score
import xgboost as xgb

DB_HOST = os.getenv("PGHOST", "localhost")
DB_PORT = int(os.getenv("PGPORT", "5432"))
DB_NAME = os.getenv("PGDATABASE", "fintech_db")
DB_USER = os.getenv("PGUSER", "fintech_user")
DB_PASSWORD = os.getenv("PGPASSWORD", "")
FP_COST_KSH = 150.0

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


def main() -> None:
    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    try:
        df = pd.read_sql(
            "SELECT * FROM mobile_money.vw_ml_features ORDER BY tx_timestamp, tx_id;",
            conn,
        )
    finally:
        conn.close()

    df["tx_timestamp"] = pd.to_datetime(df["tx_timestamp"])
    df[FEATURE_COLS] = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df["is_fraud"] = df["is_fraud"].astype(int)

    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    pos_count = max(1, int((train_df["is_fraud"] == 1).sum()))
    neg_count = int((train_df["is_fraud"] == 0).sum())

    model = xgb.XGBClassifier(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=neg_count / pos_count,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[FEATURE_COLS], train_df["is_fraud"])

    probs = model.predict_proba(test_df[FEATURE_COLS])[:, 1]
    y_true = test_df["is_fraud"].to_numpy()
    amounts = test_df["amount"].to_numpy()

    curve_rows = []
    for thresh in np.linspace(0.10, 0.95, 86):
        preds = (probs >= thresh).astype(int)
        tp = int(((y_true == 1) & (preds == 1)).sum())
        fp = int(((y_true == 0) & (preds == 1)).sum())
        fn = int(((y_true == 1) & (preds == 0)).sum())

        fraud_saved_ksh = float(amounts[(y_true == 1) & (preds == 1)].sum())
        missed_fraud_ksh = float(amounts[(y_true == 1) & (preds == 0)].sum())
        fp_cost_total_ksh = fp * FP_COST_KSH
        net_savings_ksh = fraud_saved_ksh - fp_cost_total_ksh

        precision = precision_score(y_true, preds, zero_division=0)
        recall = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)

        curve_rows.append({
            "threshold": round(float(thresh), 2),
            "alerts_triggered": int(preds.sum()),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "fraud_saved_ksh": round(fraud_saved_ksh, 2),
            "missed_fraud_ksh": round(missed_fraud_ksh, 2),
            "fp_cost_ksh": round(fp_cost_total_ksh, 2),
            "net_savings_ksh": round(net_savings_ksh, 2),
        })

    curve_df = pd.DataFrame(curve_rows)
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "threshold_cost_curve.csv")
    curve_df.to_csv(out_path, index=False)

    best_row = curve_df.loc[curve_df["net_savings_ksh"].idxmax()]
    print(f"Saved threshold cost curve to {out_path}")
    print("\n--- Best Net Savings Threshold ---")
    print(best_row.to_string())

    print("\n--- Sample Thresholds (0.25, 0.50, 0.65, 0.85) ---")
    sample = curve_df[curve_df["threshold"].isin([0.25, 0.50, 0.65, 0.85])]
    print(sample[["threshold", "alerts_triggered", "precision", "recall", "false_positives", "net_savings_ksh"]].to_string(index=False))


if __name__ == "__main__":
    main()