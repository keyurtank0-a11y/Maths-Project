# 🛡️ UPI Sentinel — Fraud & Anomaly Detection for Transactions
**JG University · BTech CSE · Probability & Statistics · Project 16**

A production-grade fraud detection system with a sleek Fintech-style Streamlit dashboard, rigorous statistical analysis, and real-time streaming detection.

---

## Quick Start (Windows)

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic data
python src/generate_data.py

# 4. Clean data, build SQLite DB, run SQL queries
python src/db_setup.py

# 5. (Optional) Run full statistical pipeline
python src/run_all.py

# 6. Launch the Streamlit dashboard
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`.

---

## Repository Structure

```
fraud-anomaly-detection/
├── data/
│   ├── raw_transactions.csv       # Raw 20,000 UPI transactions with injected flaws
│   ├── clean_transactions.csv     # Cleaned dataset (output of db_setup.py)
│   └── fraud_detection.db         # SQLite database with customers & transactions
├── sql/
│   ├── schema.sql                 # CREATE TABLE + composite index statements
│   └── analytical_queries.sql     # 5 window-function analytical queries
├── src/
│   ├── generate_data.py           # Synthetic UPI data generator (seed=42)
│   ├── db_setup.py                # Data cleaner, logger, DB loader & query runner
│   ├── dsa_streaming.py           # deque sliding window + heapq min-heap detector
│   ├── stats_models.py            # Z-Score, IQR, Gaussian, IF, Mann-Whitney, Bayes
│   └── run_all.py                 # End-to-end pipeline runner
├── notebooks/
│   └── eda_and_statistical_analysis.ipynb
├── reports/
│   ├── data_quality_log.md        # Auto-generated cleaning audit log
│   └── presentation_and_viva.md   # 8-minute script + top 5 viva Q&A
├── app.py                         # Streamlit dashboard (4 tabs)
├── requirements.txt
└── README.md
```

---

## Architecture

```mermaid
erDiagram
    CUSTOMERS {
        TEXT customer_id PK
        TEXT home_location
        REAL avg_amount
        INT  tx_count
    }
    TRANSACTIONS {
        TEXT tx_id PK
        TEXT customer_id FK
        TEXT tx_time
        REAL amount
        TEXT merchant_category
        TEXT location
        INT  is_fraud
    }
    CUSTOMERS ||--o{ TRANSACTIONS : "has"
```

---

## Dashboard Tabs

| Tab | Contents |
|-----|----------|
| 📊 Executive Overview & EDA | KPI cards, violin/box plot, hour heatmap, Z-score histogram, live SQL query viewer |
| 🎚️ Threshold & Error Trade-Off Lab | Method selector, Z-threshold slider, confusion matrix heatmap, Precision-Recall curve, financial impact calculator |
| 🧠 Bayes' Theorem & Base-Rate Paradox | Interactive base-rate slider, Bayes formula card, alert funnel chart, posterior vs. FA sweep |
| ⚡ Live Transaction Simulator | Customer history profile, amount/hour inputs, preset buttons, StreamingFraudMonitor verdict, top-5 risk leaderboard |

---

## Statistical Methods

| Method | Description | Key Output |
|--------|-------------|------------|
| Per-customer Z-Score | (amount − customer_mean) / customer_std | Z > σ → flagged |
| IQR Rule | Q3 + 1.5 × IQR fence | Upper-fence outlier |
| Gaussian Anomaly Model | Log-likelihood threshold on log-normal fit | 99th-percentile cut-off |
| Isolation Forest | Ensemble anomaly scorer on [amount, hour] | contamination=0.1% |
| Mann-Whitney U Test | Non-parametric two-sample rank test | U, p, rank-biserial r, 95% bootstrap CI |
| Bayes' Theorem | P(Fraud\|Alert) = P(Alert\|F)×P(F) / P(Alert) | Posterior + false-alarm rate |

---

## DSA Components

| Structure | Library | Purpose | Complexity |
|-----------|---------|---------|-----------|
| `deque(maxlen=W)` | `collections` | Per-customer sliding window of last W amounts | O(1) push/pop |
| `heapq` min-heap | `heapq` | Global top-K risk leaderboard (negated Z-score) | O(log K) push/pop |

---

## Key Findings

- **Fraud base rate:** 0.10% (20/20,000)
- **Mann-Whitney p-value:** < 0.001 — fraud amounts are statistically significantly higher
- **Rank-biserial effect size:** > 0.5 (large effect)
- **Bayesian false-alarm rate at 0.1% base rate:** ~91% — the base-rate paradox
- **Optimal Z-threshold:** σ = 3.0 (best precision-recall balance for this dataset)

---

## Requirements

```
pandas==2.2.2
numpy==1.26.4
scipy==1.13.1
matplotlib==3.9.0
seaborn==0.13.2
scikit-learn==1.5.0
streamlit==1.35.0
plotly==5.22.0
nbformat==5.10.4
```

---

*Built for JG University BTech CSE — Probability & Statistics Course Project*
