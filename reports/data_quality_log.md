# Data Quality Log

**Source:** `data/raw_transactions.csv`  
**Generated:** 2026-11-26 17:00:18  

## 1. Raw Dataset
- **Total rows:** 20,010

## 2. Missing Values
- **Total null cells:** 16
  - `amount`: 5
  - `merchant_category`: 5
  - `location`: 6

**Rule:** Drop rows with null in `amount`, `merchant_category`, or `location`.

- **Rows dropped:** 16

## 3. Negative Amounts
- **Found:** 5  |  **Rule:** Drop rows where `amount < 0`.

## 4. Exact Duplicates
- **Found:** 9  |  **Rule:** Keep first occurrence.

## 5. Final Dataset
- **Rows after cleaning:** 19,980
- **Rows removed:** 30
- **Fraud rows retained:** 20
- **Fraud base rate:** 0.1001%

## 6. Cleaning Rules Summary

| Issue | Rule | Rows Affected |
|---|---|---|
| Null `amount` | Drop | 5 |
| Null `merchant_category` | Drop | 5 |
| Null `location` | Drop | 6 |
| Negative `amount` | Drop | 5 |
| Exact duplicate | Keep first | 9 |
