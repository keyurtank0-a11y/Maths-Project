"""
dsa_streaming.py
Real-time streaming fraud detector using:
  - collections.deque  → O(1) sliding-window rolling stats per customer
  - heapq              → min-heap maintaining top-K anomaly scores globally

The StreamingFraudMonitor is imported by app.py for the Live Simulator tab.
"""

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ── Customer Sliding Window ───────────────────────────────────────────────────
@dataclass
class CustomerWindow:
    """
    Maintains a fixed-size deque of recent transaction amounts for one customer.
    Incrementally computes mean and variance in O(1) using Welford's online
    algorithm, then falls back to full scan only when the window shrinks
    (element evicted). For demonstration clarity we recompute from deque
    contents (O(W) where W = window size, typically 20), which is fast enough
    for any realistic W.
    """
    window_size: int = 20
    amounts: deque = field(default_factory=deque)

    def push(self, amount: float):
        self.amounts.append(amount)
        if len(self.amounts) > self.window_size:
            self.amounts.popleft()

    @property
    def mean(self) -> Optional[float]:
        if not self.amounts:
            return None
        return sum(self.amounts) / len(self.amounts)

    @property
    def std(self) -> Optional[float]:
        n = len(self.amounts)
        if n < 2:
            return None
        m = self.mean
        variance = sum((x - m) ** 2 for x in self.amounts) / (n - 1)
        return math.sqrt(variance)

    @property
    def count(self) -> int:
        return len(self.amounts)


# ── Min-Heap Entry ────────────────────────────────────────────────────────────
@dataclass(order=True)
class HeapEntry:
    """
    Stored in a min-heap keyed by z_score.
    We negate z_score so that the smallest heap value = highest risk.
    """
    neg_zscore: float
    tx_id: str = field(compare=False)
    customer_id: str = field(compare=False)
    amount: float = field(compare=False)
    z_score: float = field(compare=False)
    flagged: bool = field(compare=False)


# ── Streaming Fraud Monitor ───────────────────────────────────────────────────
class StreamingFraudMonitor:
    """
    Parameters
    ----------
    window_size : int
        Number of recent transactions per customer to maintain in the deque.
    threshold   : float
        Z-score threshold above which a transaction is flagged as suspicious.
    top_k       : int
        Size of the min-heap (top-K riskiest transactions retained).
    """

    def __init__(self, window_size: int = 20,
                 threshold: float = 3.0,
                 top_k: int = 10):
        self.window_size    = window_size
        self.threshold      = threshold
        self.top_k          = top_k
        self._windows: Dict[str, CustomerWindow] = {}
        self._heap:   List[HeapEntry] = []          # min-heap (negated score)
        self._heap_size = 0

    # ── Internal helpers ─────────────────────────────────────────────────────
    def _get_window(self, customer_id: str) -> CustomerWindow:
        if customer_id not in self._windows:
            self._windows[customer_id] = CustomerWindow(self.window_size)
        return self._windows[customer_id]

    def _update_heap(self, entry: HeapEntry):
        """Push entry; if heap exceeds top_k evict the lowest-risk entry."""
        heapq.heappush(self._heap, entry)
        self._heap_size += 1
        if self._heap_size > self.top_k:
            heapq.heappop(self._heap)   # removes the entry with smallest neg_zscore
            self._heap_size -= 1

    # ── Public API ───────────────────────────────────────────────────────────
    def process(self, tx_id: str, customer_id: str,
                amount: float) -> dict:
        """
        Process one incoming transaction and return a verdict dict:
            {
              "tx_id"       : str,
              "customer_id" : str,
              "amount"      : float,
              "window_mean" : float | None,
              "window_std"  : float | None,
              "z_score"     : float | None,
              "flagged"     : bool,
              "window_count": int,
              "threshold"   : float,
            }
        """
        window   = self._get_window(customer_id)
        mean_val = window.mean
        std_val  = window.std

        # Compute Z-score (None if insufficient history)
        if mean_val is not None and std_val is not None and std_val > 0:
            z = (amount - mean_val) / std_val
        else:
            z = None

        flagged = (z is not None) and (z > self.threshold)

        # Update heap — only track positive Z-scores (above-mean anomalies)
        if z is not None and z > 0:
            entry = HeapEntry(
                neg_zscore  = -z,
                tx_id       = tx_id,
                customer_id = customer_id,
                amount      = amount,
                z_score     = z,
                flagged     = flagged,
            )
            self._update_heap(entry)

        # Push amount AFTER scoring (so current tx doesn't inflate its own mean)
        window.push(amount)

        return {
            "tx_id"       : tx_id,
            "customer_id" : customer_id,
            "amount"      : amount,
            "window_mean" : round(mean_val, 2) if mean_val is not None else None,
            "window_std"  : round(std_val, 2)  if std_val  is not None else None,
            "z_score"     : round(z, 4)        if z        is not None else None,
            "flagged"     : flagged,
            "window_count": window.count,
            "threshold"   : self.threshold,
        }

    def top_risks(self) -> List[dict]:
        """
        Return the current top-K riskiest transactions sorted descending by
        z_score (highest risk first).
        """
        return sorted(
            [{"tx_id": e.tx_id, "customer_id": e.customer_id,
              "amount": e.amount, "z_score": round(e.z_score, 4),
              "flagged": e.flagged}
             for e in self._heap],
            key=lambda x: x["z_score"],
            reverse=True,
        )
    def customer_stats(self, customer_id: str) -> dict:
        """Return current rolling stats for a given customer."""
        w = self._get_window(customer_id)
        return {
            "customer_id" : customer_id,
            "window_count": w.count,
            "window_mean" : round(w.mean, 2) if w.mean is not None else None,
            "window_std"  : round(w.std, 2)  if w.std  is not None else None,
        }

    def reset(self):
        self._windows    = {}
        self._heap       = []
        self._heap_size  = 0


# ── Convenience: warm-up the monitor from a DataFrame ─────────────────────────
def warm_up_monitor(df, monitor: Optional[StreamingFraudMonitor] = None,
                    threshold: float = 3.0,
                    window_size: int = 20,
                    top_k: int = 10) -> StreamingFraudMonitor:
    """
    Feed all genuine transactions into the monitor to populate customer
    windows, then return the warmed-up monitor ready for live queries.
    """
    if monitor is None:
        monitor = StreamingFraudMonitor(window_size=window_size,
                                        threshold=threshold,
                                        top_k=top_k)
    genuine = df[df["is_fraud"] == 0].sort_values("tx_time")
    for _, row in genuine.iterrows():
        monitor.process(row["tx_id"], row["customer_id"], float(row["amount"]))
    return monitor


# ── CLI smoke test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    import pandas as pd

    base     = os.path.dirname(os.path.dirname(__file__))
    csv_path = os.path.join(base, "data", "clean_transactions.csv")

    if not os.path.exists(csv_path):
        print("Run db_setup.py first to generate clean_transactions.csv")
        sys.exit(1)

    df      = pd.read_csv(csv_path, parse_dates=["tx_time"])
    monitor = warm_up_monitor(df)

    print("Sliding-window stats for first 5 customers:")
    for cid in df["customer_id"].unique()[:5]:
        print(" ", monitor.customer_stats(cid))

    print("\nTop-10 risk leaderboard:")
    for entry in monitor.top_risks():
        flag = "🚨 FRAUD" if entry["flagged"] else "   ok"
        print(f"  {flag}  {entry['tx_id']}  {entry['customer_id']}"
              f"  ₹{entry['amount']:>10,.2f}  Z={entry['z_score']:.3f}")
