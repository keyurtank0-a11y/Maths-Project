# Presentation Script & Viva Q&A
**Project 16 — Fraud & Anomaly Detection for Transactions**
**JG University · BTech CSE · Probability & Statistics**

---

## 8-Minute Presentation Script

### Minute 0:00 – 0:45 | Opening Hook
*[Point to the hero banner on screen]*

> "What you're looking at is UPI Sentinel — a real-time fraud detection engine modeled after systems like Stripe Radar. Every time you tap to pay ₹60 for chai, there's a system like this running 20,000 statistical computations in the background deciding in milliseconds whether to approve or block your payment."

> "Today I'll show you exactly how that math works — using Probability Theory, Bayesian Statistics, and Data Structures — all running live."

---

### Minute 0:45 – 2:00 | Dataset & Problem Setup
*[Point to KPI cards]*

> "Our dataset: 20,000 UPI-style transactions, 500 customers, generated with numpy seed 42 for reproducibility. We enforced an **exact 0.1% fraud base rate** — just 20 fraudulent transactions hidden among 19,980 genuine ones."

> "The fraud transactions mimic three real-world archetypes: sudden high-amount spikes — 8 to 20 times a customer's normal spend; late-night anomalies — transactions at 1 to 4 AM; and rapid bursts — multiple transactions within minutes."

> "Before any analysis, we ran `db_setup.py` which cleaned the raw data: 15 null values removed, 5 negative amounts dropped, and 10 exact duplicates de-duplicated. That cleaning logic is documented in our data quality log."

---

### Minute 2:00 – 3:30 | Statistical Detection Methods
*[Switch to Tab 1 — EDA]*

> "Let's look at the distribution. Notice how genuine transaction amounts cluster tightly in log-scale — this is a log-normal distribution. Fraud transactions are outliers far to the right."

> "Our first detector uses a **per-customer Z-Score**: Z equals (Amount minus Customer Mean) divided by Customer Std Dev. When Z exceeds 3 sigma — three standard deviations from that specific customer's normal behavior — we flag it."

> "Why per-customer? Because ₹5,000 is suspicious for a street-food customer but completely normal for someone who regularly pays hotel bills."

*[Run one SQL query live]*

> "These five SQL window function queries run directly on our SQLite database. Watch this — rolling 5-transaction moving average per customer, computed with OVER PARTITION BY using composite index on customer_id and tx_time."

---

### Minute 3:30 – 5:00 | Threshold Trade-Off Lab
*[Switch to Tab 2]*

> "Here's where the engineering gets interesting. This slider controls our Z-Score threshold. Watch what happens as I move it from 1.5 to 5.0."

> "At σ=1.5: high recall but terrible precision — we're arresting innocent people. At σ=5.0: almost no false alarms but we miss most real fraud. The confusion matrix updates in real time."

> "The Precision-Recall curve shows the fundamental trade-off: you cannot maximize both simultaneously. The optimal threshold depends on the **cost of each error type** — which I've quantified here as financial impact."

> "We also compared four methods: Z-Score, IQR Rule, Gaussian Model, and Isolation Forest. Z-Score at σ=3 gave us the best balance for this fraud pattern."

---

### Minute 5:00 – 6:30 | Bayes' Theorem — The Paradox
*[Switch to Tab 3]*

> "Now the most counterintuitive result in this entire project. Suppose I build a fraud detector with 99% accuracy. How often is an alert actually fraud?"

> "Watch this funnel chart. At 0.1% base rate, out of 1,000 transactions: roughly 1 is fraud. With 99% sensitivity, we catch it. But with 1% false-positive rate applied to 999 genuine transactions, we get **9 to 10 false alarms**."

> "Bayes' theorem gives us the exact answer: P(Fraud | Alert) = 9.0%. Which means **91% of all fraud alerts are false alarms**."

> "This isn't a failure of the algorithm — it's a fundamental consequence of the base rate. This is why real fintech systems like Razorpay Thirdwatch use **multi-layer scoring** and human review queues, not binary yes/no flags."

> "Move this slider to 5% base rate — watch the false-alarm rate collapse immediately. Base rate is everything."

---

### Minute 6:30 – 8:00 | Live Demo + DSA
*[Switch to Tab 4]*

> "Let me run a live transaction. Customer CUST0042 — their historical mean spend is about ₹800 with a standard deviation of ₹300."

> "Normal transaction — ₹60 for chai at 10 AM. The StreamingFraudMonitor — built with Python's deque for O(1) sliding window rolling stats, and heapq min-heap for top-K risk tracking — returns Z-score of 0.4. Verdict: GENUINE APPROVED."

> "Now: ₹48,500 at 3 AM."

*[Click "3 AM Suspicious Transfer ₹48,500"]*

> "Z-score of 15.2 — 15 standard deviations above normal. Combined with the late-night flag: FRAUD BLOCKED. The min-heap leaderboard shows this transaction instantly at the top of the risk ranking."

> "Thank you. This project demonstrates that effective fraud detection is not just about machine learning — it's about understanding the statistical mathematics that drive every decision."

---

## Top 5 Viva Questions & Answers

### Q1: "Why use per-customer Z-Score instead of a global Z-Score?"

**Answer:**
> A global Z-Score uses the population mean and standard deviation — but fraud detection must account for **individual behavioral patterns**. A ₹10,000 transaction has a Z-Score of perhaps 2.5 globally, which is borderline. But for a customer whose mean spend is ₹200 with std dev ₹80, that same transaction has a Z-Score of **~97** — clearly anomalous for them specifically.
>
> Per-customer Z-scoring normalizes by each user's personal distribution, dramatically reducing false positives while catching true behavioral deviations. This is exactly what real UPI fraud systems do.

---

### Q2: "What is the Mann-Whitney U test, and why did you use it instead of a t-test?"

**Answer:**
> The Mann-Whitney U test is a **non-parametric rank-based hypothesis test** for comparing two independent groups. The null hypothesis is H₀: fraud amounts ≤ genuine amounts (stochastically).
>
> We chose it over the t-test because:
> 1. The t-test assumes both distributions are **Normal** — our Q-Q plot proves transaction amounts are log-normal, violating this assumption
> 2. Mann-Whitney makes **no distributional assumptions** — it only requires ordinal data
> 3. It is robust to outliers, which is essential when fraud amounts are extreme values
>
> Our result: U-statistic >> 0, p-value < 0.001 (highly significant), rank-biserial r > 0.5 (large effect). Conclusion: fraud transaction amounts are **stochastically significantly greater** than genuine ones.

---

### Q3: "Explain Bayes' Theorem in this context. Why is 91% false-alarm rate not a failure?"

**Answer:**
> Bayes' Theorem states: P(Fraud | Alert) = [P(Alert | Fraud) × P(Fraud)] / P(Alert)
>
> With:
> - P(Fraud) = 0.001 (0.1% base rate — our prior)
> - P(Alert | Fraud) = 0.95 (sensitivity — 95% true positive rate)
> - P(Alert | Genuine) = 0.01 (false positive rate = 1 − 99% specificity)
>
> Then: P(Alert) = (0.95 × 0.001) + (0.01 × 0.999) = 0.01094
>
> P(Fraud | Alert) = (0.95 × 0.001) / 0.01094 ≈ **0.0869 (8.7%)**
>
> The 91% false-alarm rate is not a system failure — it's the **mathematical consequence of the prior**. With only 1-in-1000 transactions being fraudulent, even a highly accurate detector will trigger on mostly genuine transactions. This is exactly why fraud teams **do not block transactions automatically** — they escalate to multi-factor verification. The detector's job is to rank risk, not to make binary decisions in isolation.

---

### Q4: "What is a sliding window in the context of your DSA implementation, and why O(1)?"

**Answer:**
> A **sliding window** maintains a fixed-size buffer of the K most recent observations, discarding the oldest when a new one arrives. We implement this with Python's `collections.deque(maxlen=W)`.
>
> Computing the mean and variance over W elements naively takes O(W) time — you'd sum all W values on each new transaction. With a **deque**, appending and popping are both O(1) amortized. We recompute from the deque contents in O(W) where W=20, which is O(1) relative to the dataset size N.
>
> The **min-heap** (`heapq`) maintains the top-K highest-risk transactions. Heap push/pop are O(log K), so processing each transaction is O(log K + W) = O(1) since K and W are fixed constants, not growing with N.
>
> This matters for production: processing 1 million transactions per second requires constant-time operations — not O(N) rescans.

---

### Q5: "How do SQL window functions help in fraud detection? Explain OVER (PARTITION BY ...)."

**Answer:**
> SQL window functions compute values **across a set of rows related to the current row** without collapsing them into groups (unlike GROUP BY). The key clause is `OVER (PARTITION BY customer_id ORDER BY tx_time)`.
>
> - `PARTITION BY customer_id` creates a separate computation frame for each customer — equivalent to per-customer grouping but keeping all rows visible
> - `ORDER BY tx_time` establishes the temporal sequence within each partition
> - `ROWS BETWEEN 4 PRECEDING AND CURRENT ROW` limits the frame to the 5 most recent rows
>
> For fraud detection, this gives us:
> - Rolling 5-transaction average: detects sudden spending spikes above recent baseline
> - LAG() time gap: flags rapid bursts (< 2 minutes between transactions = velocity attack)
> - DENSE_RANK(): identifies if any top-3 transaction is anomalously high
>
> The composite index `idx_customer_time ON transactions(customer_id, tx_time)` ensures the ORDER BY inside OVER uses an index scan rather than a sort, reducing query time from O(N log N) to O(N).
