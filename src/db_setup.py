"""
db_setup.py  -  Clean data, write quality log, build SQLite DB, run queries.
JG University  |  BTech CSE  |  Project 16
"""

import os
import sqlite3
import pandas as pd
import numpy as np

BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CSV     = os.path.join(BASE, "data", "raw_transactions.csv")
CLEAN_CSV   = os.path.join(BASE, "data", "clean_transactions.csv")
DB_PATH     = os.path.join(BASE, "data", "fraud_detection.db")
SCHEMA_SQL  = os.path.join(BASE, "sql", "schema.sql")
QUERIES_SQL = os.path.join(BASE, "sql", "analytical_queries.sql")
LOG_PATH    = os.path.join(BASE, "reports", "data_quality_log.md")


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV, parse_dates=["tx_time"])
    print(f"Loaded {len(df):,} raw rows.")
    return df


def clean_and_log(df: pd.DataFrame) -> pd.DataFrame:
    log = []
    log.append("# Data Quality Log\n\n")
    log.append(f"**Source:** `data/raw_transactions.csv`  \n")
    log.append(f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}  \n\n")

    raw_rows    = len(df)
    null_counts = df.isnull().sum()
    total_nulls = int(null_counts.sum())

    log.append(f"## 1. Raw Dataset\n- **Total rows:** {raw_rows:,}\n\n")

    log.append("## 2. Missing Values\n")
    log.append(f"- **Total null cells:** {total_nulls}\n")
    for col, cnt in null_counts[null_counts > 0].items():
        log.append(f"  - `{col}`: {cnt}\n")
    log.append("\n**Rule:** Drop rows with null in `amount`, `merchant_category`, or `location`.\n\n")

    before = len(df)
    df     = df.dropna(subset=["amount", "merchant_category", "location"])
    dropped_nulls = before - len(df)
    log.append(f"- **Rows dropped:** {dropped_nulls}\n\n")

    neg_mask = df["amount"] < 0
    n_neg    = int(neg_mask.sum())
    log.append("## 3. Negative Amounts\n")
    log.append(f"- **Found:** {n_neg}  |  **Rule:** Drop rows where `amount < 0`.\n\n")
    df = df[~neg_mask]

    dup_mask = df.duplicated()
    n_dups   = int(dup_mask.sum())
    log.append("## 4. Exact Duplicates\n")
    log.append(f"- **Found:** {n_dups}  |  **Rule:** Keep first occurrence.\n\n")
    df = df.drop_duplicates()

    clean_rows = len(df)
    log.append("## 5. Final Dataset\n")
    log.append(f"- **Rows after cleaning:** {clean_rows:,}\n")
    log.append(f"- **Rows removed:** {raw_rows - clean_rows:,}\n")
    log.append(f"- **Fraud rows retained:** {int(df['is_fraud'].sum())}\n")
    log.append(f"- **Fraud base rate:** {df['is_fraud'].mean()*100:.4f}%\n\n")

    log.append("## 6. Cleaning Rules Summary\n\n")
    log.append("| Issue | Rule | Rows Affected |\n|---|---|---|\n")
    log.append(f"| Null `amount` | Drop | {null_counts.get('amount', 0)} |\n")
    log.append(f"| Null `merchant_category` | Drop | {null_counts.get('merchant_category', 0)} |\n")
    log.append(f"| Null `location` | Drop | {null_counts.get('location', 0)} |\n")
    log.append(f"| Negative `amount` | Drop | {n_neg} |\n")
    log.append(f"| Exact duplicate | Keep first | {n_dups} |\n")

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.writelines(log)
    print(f"[OK] Data quality log -> {LOG_PATH}")
    return df


def save_clean(df: pd.DataFrame):
    df.to_csv(CLEAN_CSV, index=False)
    print(f"[OK] Clean CSV -> {CLEAN_CSV}  ({len(df):,} rows)")


def build_db(df: pd.DataFrame):
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)

    with open(SCHEMA_SQL, encoding="utf-8") as f:
        conn.executescript(f.read())
    print("[OK] Schema applied.")

    # customers table
    customers = (df[["customer_id", "location"]]
                   .drop_duplicates("customer_id")
                   .rename(columns={"location": "home_location"}))
    stats = (df.groupby("customer_id")["amount"]
               .agg(avg_amount="mean", tx_count="count").reset_index())
    customers = customers.merge(stats, on="customer_id", how="left")
    customers["avg_amount"] = customers["avg_amount"].round(2)
    customers.to_sql("customers", conn, if_exists="append", index=False)
    print(f"[OK] Inserted {len(customers):,} customers.")

    # transactions table
    tx = df[["tx_id", "customer_id", "tx_time", "amount",
             "merchant_category", "location", "is_fraud"]].copy()
    tx["tx_time"] = tx["tx_time"].astype(str)
    tx.to_sql("transactions", conn, if_exists="append", index=False)
    print(f"[OK] Inserted {len(tx):,} transactions.")

    conn.close()
    print(f"[OK] SQLite DB -> {DB_PATH}")


def run_queries():
    conn = sqlite3.connect(DB_PATH)
    with open(QUERIES_SQL, encoding="utf-8") as f:
        raw_sql = f.read()

    blocks = [b.strip() for b in raw_sql.split("---QUERY") if b.strip()]
    for i, block in enumerate(blocks, 1):
        lines = block.split("\n")
        title = lines[0].strip()
        sql   = "\n".join(lines[1:]).strip()
        try:
            result = pd.read_sql_query(sql, conn)
            print(f"\n-- Query {i}: {title} --")
            print(result.head(5).to_string(index=False))
        except Exception as e:
            print(f"  Query {i} error: {e}")
    conn.close()


def main():
    df_raw   = load_raw()
    df_clean = clean_and_log(df_raw)
    save_clean(df_clean)
    build_db(df_clean)
    run_queries()
    print("\n[OK] db_setup.py complete.")


if __name__ == "__main__":
    main()
