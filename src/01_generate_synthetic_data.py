import io
import os
import uuid
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import psycopg2
from faker import Faker

# Configuration (override via environment variables if needed)
DB_HOST = os.getenv("PGHOST", "localhost")
DB_PORT = int(os.getenv("PGPORT", "5432"))
DB_NAME = os.getenv("PGDATABASE", "fintech_db")
DB_USER = os.getenv("PGUSER", "fintech_user")
DB_PASSWORD = os.getenv("PGPASSWORD", "")

NUM_CUSTOMERS = 4500
NUM_AGENTS = 350
NUM_MERCHANTS = 650
NUM_NORMAL_TX = 120000
START_DATE = datetime(2026, 9, 1, 0, 0, 0)
DAYS_SPAN = 90

REGIONS = [
    "Nairobi", "Nakuru", "Mombasa", "Kisumu",
    "Eldoret", "Kiambu", "Nyeri", "Machakos"
]

TX_TYPES = ["CASH_IN", "CASH_OUT", "P2P_TRANSFER", "PAYBILL", "TILL"]
TX_WEIGHTS = [0.14, 0.22, 0.34, 0.14, 0.16]

rng = np.random.default_rng(42)
fake = Faker()
Faker.seed(42)


def generate_accounts() -> tuple[pd.DataFrame, dict[str, float]]:
    records = []
    balances: dict[str, float] = {}

# 1. Customers
    for i in range(1, NUM_CUSTOMERS + 1):
        acc_id = f"CUST_{i:06d}"
        kyc = int(rng.choice([1, 2, 3], p=[0.45, 0.40, 0.15]))
        avg_vol = round(float(rng.lognormal(mean=9.2, sigma=0.85)), 2)
        created_at = START_DATE - timedelta(days=int(rng.integers(15, 730)))
        init_min = 500.0
        init_max = max(init_min + 100.0, round(avg_vol * 0.6, 2))
        init_bal = round(float(rng.uniform(init_min, init_max)), 2)

        records.append({
            "account_id": acc_id,
            "account_type": "CUSTOMER",
            "region": str(rng.choice(REGIONS)),
            "kyc_tier": kyc,
            "created_at": created_at,
            "avg_monthly_volume": avg_vol,
        })
        balances[acc_id] = init_bal

    # 2. Agents (higher float / volume)
    for i in range(1, NUM_AGENTS + 1):
        acc_id = f"AGNT_{i:06d}"
        avg_vol = round(float(rng.lognormal(mean=12.3, sigma=0.65)), 2)
        created_at = START_DATE - timedelta(days=int(rng.integers(60, 900)))
        init_bal = round(float(rng.uniform(25000, 250000)), 2)

        records.append({
            "account_id": acc_id,
            "account_type": "AGENT",
            "region": str(rng.choice(REGIONS)),
            "kyc_tier": 3,
            "created_at": created_at,
            "avg_monthly_volume": avg_vol,
        })
        balances[acc_id] = init_bal

    # 3. Merchants
    for i in range(1, NUM_MERCHANTS + 1):
        acc_id = f"MRCH_{i:06d}"
        avg_vol = round(float(rng.lognormal(mean=11.4, sigma=0.75)), 2)
        created_at = START_DATE - timedelta(days=int(rng.integers(30, 800)))
        init_bal = round(float(rng.uniform(10000, 120000)), 2)

        records.append({
            "account_id": acc_id,
            "account_type": "MERCHANT",
            "region": str(rng.choice(REGIONS)),
            "kyc_tier": 3,
            "created_at": created_at,
            "avg_monthly_volume": avg_vol,
        })
        balances[acc_id] = init_bal

    return pd.DataFrame(records), balances


def make_tx_row(
    tx_ts: datetime,
    tx_type: str,
    sender_id: str,
    receiver_id: str,
    amount: float,
    balances: dict[str, float],
    device_id: str,
    is_fraud: bool,
    fraud_typology: str,
) -> dict:
    old_bal = balances.get(sender_id, 5000.0)
    # Top up balance if needed for legitimate or scripted fraud drain
    if old_bal < amount:
        old_bal = round(amount * float(rng.uniform(1.05, 1.8)), 2)

    new_bal = round(max(0.0, old_bal - amount), 2)
    actual_amt = round(old_bal - new_bal, 2)
    balances[sender_id] = new_bal

    if receiver_id in balances:
        balances[receiver_id] = round(balances[receiver_id] + actual_amt, 2)

    return {
        "tx_id": f"TX_{uuid.uuid4().hex[:20].upper()}",
        "tx_timestamp": tx_ts,
        "tx_type": tx_type,
        "sender_id": sender_id,
        "receiver_id": receiver_id,
        "amount": actual_amt,
        "sender_old_balance": old_bal,
        "sender_new_balance": new_bal,
        "device_id": device_id,
        "is_fraud": is_fraud,
        "fraud_typology": fraud_typology,
    }


def generate_transactions(accounts_df: pd.DataFrame, balances: dict[str, float]) -> pd.DataFrame:
    customers = accounts_df[accounts_df["account_type"] == "CUSTOMER"]["account_id"].tolist()
    agents = accounts_df[accounts_df["account_type"] == "AGENT"]["account_id"].tolist()
    merchants = accounts_df[accounts_df["account_type"] == "MERCHANT"]["account_id"].tolist()
    all_receivers = customers + agents + merchants

    # Assign sticky devices per account (with occasional normal device change)
    primary_devices = {acc: f"DEV-{uuid.uuid4().hex[:12]}" for acc in accounts_df["account_id"]}
    rows: list[dict] = []

    # 1. Normal background transactions
    total_seconds = DAYS_SPAN * 86400
    offsets = np.sort(rng.integers(0, total_seconds, size=NUM_NORMAL_TX))

    for sec in offsets:
        tx_ts = START_DATE + timedelta(seconds=int(sec))
        tx_type = str(rng.choice(TX_TYPES, p=TX_WEIGHTS))
        sender = str(rng.choice(customers))

        if tx_type == "CASH_OUT":
            receiver = str(rng.choice(agents))
            amt = float(np.clip(rng.lognormal(mean=7.1, sigma=0.9), 100, 120000))
        elif tx_type == "CASH_IN":
            receiver = sender
            sender = str(rng.choice(agents))
            amt = float(np.clip(rng.lognormal(mean=7.3, sigma=0.85), 100, 150000))
        elif tx_type in ("PAYBILL", "TILL"):
            receiver = str(rng.choice(merchants))
            amt = float(np.clip(rng.lognormal(mean=6.5, sigma=0.95), 50, 95000))
        else:  # P2P_TRANSFER
            receiver = str(rng.choice(all_receivers))
            while receiver == sender:
                receiver = str(rng.choice(all_receivers))
            amt = float(np.clip(rng.lognormal(mean=6.8, sigma=0.9), 50, 100000))

        # 3% chance of legitimate new device
        dev = primary_devices[sender] if rng.random() > 0.03 else f"DEV-{uuid.uuid4().hex[:12]}"
        if rng.random() <= 0.03:
            primary_devices[sender] = dev

        rows.append(make_tx_row(
            tx_ts=tx_ts,
            tx_type=tx_type,
            sender_id=sender,
            receiver_id=receiver,
            amount=round(amt, 2),
            balances=balances,
            device_id=dev,
            is_fraud=False,
            fraud_typology="NONE",
        ))

    # 2. Fraud Typology A: SMURFING (multiple P2P transfers just under KSh 70,000 within 30 mins)
    for _ in range(180):
        sender = str(rng.choice(customers))
        base_ts = START_DATE + timedelta(seconds=int(rng.integers(3600, total_seconds - 3600)))
        burst_count = int(rng.integers(3, 6))
        for b in range(burst_count):
            receiver = str(rng.choice(customers))
            while receiver == sender:
                receiver = str(rng.choice(customers))
            amt = round(float(rng.uniform(65200.0, 69850.0)), 2)
            # Ensure sender has enough balance to sustain structuring burst
            balances[sender] = max(balances[sender], amt * 1.5)
            rows.append(make_tx_row(
                tx_ts=base_ts + timedelta(minutes=int(rng.integers(1, 28))),
                tx_type="P2P_TRANSFER",
                sender_id=sender,
                receiver_id=receiver,
                amount=amt,
                balances=balances,
                device_id=primary_devices[sender],
                is_fraud=True,
                fraud_typology="SMURFING",
            ))

    # 3. Fraud Typology B: SIM_SWAP (new device + off-hours 1:00-4:30 AM + draining >92% of balance)
    for _ in range(320):
        sender = str(rng.choice(customers))
        day_offset = int(rng.integers(1, DAYS_SPAN - 1))
        hour = int(rng.integers(1, 5))
        minute = int(rng.integers(0, 59))
        tx_ts = START_DATE + timedelta(days=day_offset, hours=hour, minutes=minute)

        cur_bal = max(balances[sender], float(rng.uniform(15000, 180000)))
        balances[sender] = cur_bal
        drain_amt = round(cur_bal * float(rng.uniform(0.93, 0.99)), 2)
        tx_type = str(rng.choice(["P2P_TRANSFER", "CASH_OUT"]))
        receiver = str(rng.choice(agents if tx_type == "CASH_OUT" else customers))
        new_dev = f"DEV-SWAP-{uuid.uuid4().hex[:10]}"

        rows.append(make_tx_row(
            tx_ts=tx_ts,
            tx_type=tx_type,
            sender_id=sender,
            receiver_id=receiver,
            amount=drain_amt,
            balances=balances,
            device_id=new_dev,
            is_fraud=True,
            fraud_typology="SIM_SWAP",
        ))

    # 4. Fraud Typology C: AGENT_COLLUSION (agent processing 15+ rapid cash-outs in ~1 hour)
    for _ in range(65):
        colluding_agent = str(rng.choice(agents))
        base_ts = START_DATE + timedelta(seconds=int(rng.integers(3600, total_seconds - 7200)))
        batch_size = int(rng.integers(15, 22))
        for k in range(batch_size):
            victim_or_mule = str(rng.choice(customers))
            amt = round(float(rng.uniform(4000, 35000)), 2)
            rows.append(make_tx_row(
                tx_ts=base_ts + timedelta(minutes=int(rng.integers(0, 55)), seconds=k * 12),
                tx_type="CASH_OUT",
                sender_id=victim_or_mule,
                receiver_id=colluding_agent,
                amount=amt,
                balances=balances,
                device_id=primary_devices[victim_or_mule],
                is_fraud=True,
                fraud_typology="AGENT_COLLUSION",
            ))

    # 5. Fraud Typology D: DORMANT_WAKEUP (sudden large cash-out after quiet period)
    for _ in range(260):
        sender = str(rng.choice(customers))
        tx_ts = START_DATE + timedelta(days=int(rng.integers(62, DAYS_SPAN - 1)), hours=int(rng.integers(0, 23)))
        amt = round(float(rng.uniform(35000, 140000)), 2)
        balances[sender] = max(balances[sender], amt * 1.2)
        rows.append(make_tx_row(
            tx_ts=tx_ts,
            tx_type="CASH_OUT",
            sender_id=sender,
            receiver_id=str(rng.choice(agents)),
            amount=amt,
            balances=balances,
            device_id=primary_devices[sender],
            is_fraud=True,
            fraud_typology="DORMANT_WAKEUP",
        ))

    tx_df = pd.DataFrame(rows)
    # Deduplicate tx_id just in case and sort chronologically
    tx_df = tx_df.drop_duplicates(subset=["tx_id"]).sort_values("tx_timestamp").reset_index(drop=True)
    return tx_df


def bulk_copy_df(conn, df: pd.DataFrame, table_name: str, columns: list[str]) -> None:
    buf = io.StringIO()
    df[columns].to_csv(buf, sep="\t", header=False, index=False, na_rep="\\N")
    buf.seek(0)

    col_list = ", ".join(columns)
    sql = f"COPY {table_name} ({col_list}) FROM STDIN WITH (FORMAT text, NULL '\\N')"

    with conn.cursor() as cur:
        cur.copy_expert(sql, buf)
        
def main() -> None:
    print("Generating synthetic accounts and transactions...")
    accounts_df, balances = generate_accounts()
    tx_df = generate_transactions(accounts_df, balances)

    fraud_count = int(tx_df["is_fraud"].sum())
    fraud_rate = (fraud_count / len(tx_df)) * 100
    print(f"Accounts generated: {len(accounts_df):,}")
    print(f"Transactions generated: {len(tx_df):,} | Fraud rows: {fraud_count:,} ({fraud_rate:.2f}%)")
    print(tx_df["fraud_typology"].value_counts())

    print(f"Connecting to PostgreSQL database '{DB_NAME}' at {DB_HOST}:{DB_PORT}...")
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
                # Clear prior synthetic run if re-running script
                cur.execute("TRUNCATE TABLE mobile_money.fact_fraud_scores, mobile_money.fact_transactions, mobile_money.dim_accounts CASCADE;")

            bulk_copy_df(
                conn,
                accounts_df,
                "mobile_money.dim_accounts",
                ["account_id", "account_type", "region", "kyc_tier", "created_at", "avg_monthly_volume"],
            )
            bulk_copy_df(
                conn,
                tx_df,
                "mobile_money.fact_transactions",
                [
                    "tx_id", "tx_timestamp", "tx_type", "sender_id", "receiver_id",
                    "amount", "sender_old_balance", "sender_new_balance",
                    "device_id", "is_fraud", "fraud_typology",
                ],
            )
        print("Successfully loaded dim_accounts and fact_transactions into PostgreSQL.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()