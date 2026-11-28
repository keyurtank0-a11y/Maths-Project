-- schema.sql
-- SQLite schema for Fraud & Anomaly Detection (JG University, Project 16)

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ── Customers ────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS customers (
    customer_id   TEXT PRIMARY KEY,
    home_location TEXT NOT NULL,
    avg_amount    REAL NOT NULL DEFAULT 0.0,
    tx_count      INTEGER NOT NULL DEFAULT 0
);

-- ── Transactions ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS transactions (
    tx_id              TEXT PRIMARY KEY,
    customer_id        TEXT NOT NULL,
    tx_time            TEXT NOT NULL,     -- ISO-8601 string stored as TEXT in SQLite
    amount             REAL NOT NULL,
    merchant_category  TEXT NOT NULL,
    location           TEXT NOT NULL,
    is_fraud           INTEGER NOT NULL DEFAULT 0,

    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- ── Composite index (required for window function ORDER BY performance) ───────
CREATE INDEX IF NOT EXISTS idx_customer_time
    ON transactions (customer_id, tx_time);

-- ── Additional helper indexes ─────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_fraud
    ON transactions (is_fraud);

CREATE INDEX IF NOT EXISTS idx_merchant
    ON transactions (merchant_category);
