-- analytical_queries.sql
-- 5 analytical SQL window-function queries
-- JG University | BTech CSE | Project 16
-- Separator used by db_setup.py parser: "---QUERY"

---QUERY Rolling 5-Transaction Moving Average per Customer
SELECT
    tx_id,
    customer_id,
    tx_time,
    amount,
    ROUND(
        AVG(amount) OVER (
            PARTITION BY customer_id
            ORDER BY tx_time
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ), 2
    ) AS rolling_avg_5tx,
    is_fraud
FROM transactions
ORDER BY customer_id, tx_time
LIMIT 500;

---QUERY Minutes Gap Between Consecutive Transactions (LAG)
SELECT
    tx_id,
    customer_id,
    tx_time,
    amount,
    LAG(tx_time) OVER (
        PARTITION BY customer_id
        ORDER BY tx_time
    ) AS prev_tx_time,
    ROUND(
        (JULIANDAY(tx_time) - JULIANDAY(
            LAG(tx_time) OVER (
                PARTITION BY customer_id
                ORDER BY tx_time
            )
        )) * 1440.0, 2
    ) AS minutes_since_last_tx,
    is_fraud
FROM transactions
ORDER BY customer_id, tx_time
LIMIT 500;

---QUERY Rolling 24-Hour Transaction Velocity per Customer
SELECT
    tx_id,
    customer_id,
    tx_time,
    amount,
    COUNT(*) OVER (
        PARTITION BY customer_id
        ORDER BY JULIANDAY(tx_time)
        RANGE BETWEEN 1.0 PRECEDING AND CURRENT ROW
    ) AS tx_velocity_24h,
    is_fraud
FROM transactions
ORDER BY customer_id, tx_time
LIMIT 500;

---QUERY Percentage Deviation from Customer Mean Amount
SELECT
    t.tx_id,
    t.customer_id,
    t.tx_time,
    t.amount,
    c.avg_amount AS customer_mean,
    ROUND(
        ((t.amount - AVG(t.amount) OVER (PARTITION BY t.customer_id)) /
         NULLIF(AVG(t.amount) OVER (PARTITION BY t.customer_id), 0)) * 100.0
    , 2) AS pct_deviation_from_mean,
    t.is_fraud
FROM transactions t
JOIN customers c ON t.customer_id = c.customer_id
ORDER BY ABS(pct_deviation_from_mean) DESC
LIMIT 500;

---QUERY DENSE_RANK Top-3 Highest-Amount Transactions per Customer
SELECT *
FROM (
    SELECT
        tx_id,
        customer_id,
        tx_time,
        amount,
        merchant_category,
        is_fraud,
        DENSE_RANK() OVER (
            PARTITION BY customer_id
            ORDER BY amount DESC
        ) AS amount_rank
    FROM transactions
) ranked
WHERE amount_rank <= 3
ORDER BY customer_id, amount_rank
LIMIT 500;
