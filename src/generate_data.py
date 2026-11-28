"""
generate_data.py  -  Generates 20,000 synthetic UPI-style transactions.
JG University  |  BTech CSE  |  Project 16  |  seed=42
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N_TRANSACTIONS = 20_000
N_CUSTOMERS    = 500
N_FRAUD        = 20          # exact 0.10 % base rate
N_GENUINE      = N_TRANSACTIONS - N_FRAUD

MERCHANT_CATS = ["Groceries", "Food & Dining", "Travel", "Shopping",
                 "Utilities", "Entertainment", "Healthcare", "Education",
                 "Fuel", "Transfer"]

LOCATIONS = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad",
             "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow"]

START_DATE = datetime(2024, 1, 1)
END_DATE   = datetime(2024, 12, 31)
TOTAL_DAYS = (END_DATE - START_DATE).days

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "data")
RAW_CSV = os.path.join(OUT_DIR, "raw_transactions.csv")


def build_customer_profiles() -> pd.DataFrame:
    cids      = [f"CUST{str(i).zfill(4)}" for i in range(1, N_CUSTOMERS + 1)]
    means     = np.clip(np.random.lognormal(6.5, 0.8, N_CUSTOMERS), 50, 25_000)
    stds      = means * np.random.uniform(0.2, 0.6, N_CUSTOMERS)
    pref_hrs  = np.clip(np.random.normal(13, 3, N_CUSTOMERS), 7, 22).astype(int)
    locs      = np.random.choice(LOCATIONS, N_CUSTOMERS)
    return pd.DataFrame({
        "customer_id"  : cids,
        "mean_amount"  : np.round(means, 2),
        "std_amount"   : np.round(stds, 2),
        "pref_hour"    : pref_hrs,
        "home_location": locs,
    }).set_index("customer_id")


def generate_genuine(profiles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _ in range(N_GENUINE):
        cid     = np.random.choice(profiles.index)
        p       = profiles.loc[cid]
        amount  = max(1.0, np.random.normal(p["mean_amount"], p["std_amount"]))
        hour    = int(np.clip(np.random.normal(p["pref_hour"], 2), 0, 23))
        minute  = int(np.random.randint(0, 60))
        day_off = int(np.random.randint(0, TOTAL_DAYS))
        tx_time = START_DATE + timedelta(days=day_off, hours=hour, minutes=minute)
        rows.append({
            "customer_id"      : cid,
            "tx_time"          : tx_time,
            "amount"           : round(amount, 2),
            "merchant_category": np.random.choice(MERCHANT_CATS),
            "location"         : p["home_location"] if np.random.rand() < 0.80
                                 else np.random.choice(LOCATIONS),
            "is_fraud"         : 0,
        })
    return pd.DataFrame(rows)


def generate_fraud(profiles: pd.DataFrame) -> pd.DataFrame:
    """
    Three fraud archetypes (round-robin):
      0 - High-amount spike   (8-20x mean, daytime)
      1 - Late-night anomaly  (3-8x mean, 1-4 AM)
      2 - Rapid burst         (5-15x mean, 11 PM-4 AM)
    """
    rows        = []
    fraud_custs = np.random.choice(profiles.index, size=N_FRAUD, replace=False)
    for i, cid in enumerate(fraud_custs):
        p         = profiles.loc[cid]
        mean_amt  = float(p["mean_amount"])
        archetype = i % 3

        if archetype == 0:
            amount = round(mean_amt * np.random.uniform(8, 20), 2)
            hour   = int(np.random.randint(8, 22))
        elif archetype == 1:
            amount = round(mean_amt * np.random.uniform(3, 8), 2)
            hour   = int(np.random.choice([1, 2, 3, 4]))
        else:
            amount = round(mean_amt * np.random.uniform(5, 15), 2)
            hour   = int(np.random.choice([0, 1, 2, 3, 23]))

        minute  = int(np.random.randint(0, 60))
        day_off = int(np.random.randint(0, TOTAL_DAYS))
        tx_time = START_DATE + timedelta(days=day_off, hours=hour, minutes=minute)

        other_locs = [l for l in LOCATIONS if l != p["home_location"]] or LOCATIONS
        rows.append({
            "customer_id"      : cid,
            "tx_time"          : tx_time,
            "amount"           : amount,
            "merchant_category": np.random.choice(["Transfer", "Shopping", "Travel"]),
            "location"         : np.random.choice(other_locs),
            "is_fraud"         : 1,
        })
    return pd.DataFrame(rows)


def inject_flaws(df: pd.DataFrame) -> pd.DataFrame:
    df  = df.copy()
    rng = np.random.default_rng(42)

    # ~15 nulls across three columns (5 each)
    for col in ["amount", "merchant_category", "location"]:
        idx = rng.choice(df.index, size=5, replace=False)
        df.loc[idx, col] = np.nan

    # ~10 exact duplicate rows
    dup_idx = rng.choice(df.index, size=10, replace=False)
    df = pd.concat([df, df.loc[dup_idx].copy()], ignore_index=True)

    # ~5 negative amounts
    valid_idx = df[df["amount"].notna()].index
    neg_idx   = rng.choice(valid_idx, size=5, replace=False)
    df.loc[neg_idx, "amount"] = df.loc[neg_idx, "amount"] * -1

    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Building customer profiles...")
    profiles = build_customer_profiles()

    print("Generating genuine transactions...")
    genuine = generate_genuine(profiles)

    print("Generating fraudulent transactions...")
    fraud = generate_fraud(profiles)

    combined = (pd.concat([genuine, fraud], ignore_index=True)
                  .sample(frac=1, random_state=42)
                  .reset_index(drop=True))
    combined.insert(0, "tx_id",
                    ["TXN" + str(i).zfill(6) for i in range(1, len(combined) + 1)])

    print("Injecting data-quality flaws...")
    raw = inject_flaws(combined)

    raw.to_csv(RAW_CSV, index=False)
    print(f"[OK] Saved {len(raw):,} rows -> {RAW_CSV}")
    print(f"     Fraud rows : {int(raw['is_fraud'].sum())}")
    print(f"     Null cells : {int(raw.isnull().sum().sum())}")
    print(f"     Duplicates : {int(raw.duplicated().sum())}")
    neg = pd.to_numeric(raw['amount'], errors='coerce') < 0
    print(f"     Negatives  : {int(neg.sum())}")


if __name__ == "__main__":
    main()
