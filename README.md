# Mobile Money Fraud & Anomaly Detection Engine

An end-to-end FinTech fraud detection and risk analytics pipeline designed for Kenyan mobile-money transaction networks. It combines a normalized PostgreSQL data warehouse, synthetic transaction generation across four real-world fraud typologies, an imbalanced XGBoost classifier with cost-curve threshold optimization, and a three-page interactive Power BI Command Center.

![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18.2-336791?logo=postgresql&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-EB5424)
![Power BI](https://img.shields.io/badge/Power%20BI-Desktop-F2C811?logo=powerbi&logoColor=black)

---

## Key Highlights & Results

- **Scale & Realism:** Generated **5,500 accounts** and **122,444 transactions** (2.00% fraud rate) modeled on Kenyan mobile-money behavior (`CASH_IN`, `CASH_OUT`, `P2P_TRANSFER`, `PAYBILL`, `TILL`) across major regions (Nairobi, Mombasa, Kisumu, Nakuru, Eldoret, Kiambu, Nyeri, Machakos).
- **Model Performance:** Trained an imbalanced **XGBoost** classifier on a **chronological 80/20 split** ($n = 24,489$ test transactions) to prevent data leakage, achieving a **PR-AUC of 0.9985**.
- **Business-First Thresholding:** Rather than defaulting to a `0.50` probability cutoff, a cost-curve analysis (factoring in **KSh 150** operational cost per false positive alert) identified an optimal operating threshold of **`0.25`**:
  - **Precision:** `91.08%`
  - **Recall:** `99.81%`
  - **Net Test Savings:** **KSh 34,150,751.67**

---

## Architecture

```text
Synthetic Data Generator (Python / Faker)
            │
            ▼
PostgreSQL Warehouse (`fintech_db` / schema: `mobile_money`)
  ├── dim_accounts
  ├── fact_transactions
  ├── fact_fraud_scores
  ├── vw_ml_features       (SQL feature engineering)
  └── vw_fraud_dashboard   (Reporting view)
            │
            ▼
ML & Calibration Pipeline (Python / XGBoost)
  ├── Chronological 80/20 train/test split
  ├── Risk scoring -> `fact_fraud_scores`
  └── Cost-curve sweep -> `data/threshold_cost_curve.csv`
            │
            ▼
Power BI Command Center (`fraud_risk_command_center.pbix`)
  ├── Page 1: Executive Risk Overview
  ├── Page 2: Analyst Alert Triage Queue
  └── Page 3: Threshold & Model Calibration