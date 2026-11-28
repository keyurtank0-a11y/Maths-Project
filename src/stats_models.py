"""
stats_models.py
Complete statistical analysis module for Fraud & Anomaly Detection.

Implements:
  1. Z-Score anomaly detection (per-customer)
  2. IQR Rule  (Q3 + 1.5 × IQR)
  3. Gaussian Anomaly Model  (log-likelihood threshold)
  4. Isolation Forest comparison
  5. Mann-Whitney U test with rank-biserial effect size & 95 % bootstrap CI
  6. Bayesian Posterior P(Fraud | Alert) — theoretical vs. experimental
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, precision_score,
                              recall_score, f1_score)
from typing import Dict, Tuple

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE      = os.path.dirname(os.path.dirname(__file__))
CLEAN_CSV = os.path.join(BASE, "data", "clean_transactions.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Z-Score Detector
# ─────────────────────────────────────────────────────────────────────────────
def zscore_detector(df: pd.DataFrame, threshold: float = 3.0) -> pd.Series:
    """
    Per-customer Z-score of transaction amount.
    Returns a boolean Series (True = flagged anomaly).
    """
    df = df.copy()
    df["cust_mean"] = df.groupby("customer_id")["amount"].transform("mean")
    df["cust_std"]  = df.groupby("customer_id")["amount"].transform("std").fillna(1e-9)
    df["z_score"]   = (df["amount"] - df["cust_mean"]) / df["cust_std"]
    return df["z_score"] > threshold


def compute_zscores(df: pd.DataFrame) -> pd.Series:
    """Return raw Z-score values (not boolean)."""
    df = df.copy()
    df["cust_mean"] = df.groupby("customer_id")["amount"].transform("mean")
    df["cust_std"]  = df.groupby("customer_id")["amount"].transform("std").fillna(1e-9)
    return (df["amount"] - df["cust_mean"]) / df["cust_std"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. IQR Rule
# ─────────────────────────────────────────────────────────────────────────────
def iqr_detector(df: pd.DataFrame, multiplier: float = 1.5) -> pd.Series:
    """
    Global IQR fence: Q3 + multiplier × IQR.
    Returns boolean Series.
    """
    q1  = df["amount"].quantile(0.25)
    q3  = df["amount"].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + multiplier * iqr
    return df["amount"] > upper_fence


# ─────────────────────────────────────────────────────────────────────────────
# 3. Gaussian Anomaly Model
# ─────────────────────────────────────────────────────────────────────────────
def gaussian_detector(df: pd.DataFrame,
                      threshold_percentile: float = 99.5) -> pd.Series:
    """
    Fits a Gaussian to genuine transaction amounts (log-transformed).
    Flags observations whose log-likelihood falls below the percentile cut-off.
    Returns boolean Series.
    """
    genuine = df[df["is_fraud"] == 0]["amount"]
    log_amounts = np.log1p(genuine)
    mu, sigma = log_amounts.mean(), log_amounts.std()
    if sigma < 1e-9:
        sigma = 1e-9

    log_all   = np.log1p(df["amount"])
    log_probs = scipy_stats.norm.logpdf(log_all, loc=mu, scale=sigma)

    # Use only genuine log-probs to set the threshold
    genuine_log_probs = scipy_stats.norm.logpdf(np.log1p(genuine), loc=mu, scale=sigma)
    threshold = np.percentile(genuine_log_probs, 100 - threshold_percentile)
    return log_probs < threshold


# ─────────────────────────────────────────────────────────────────────────────
# 4. Isolation Forest
# ─────────────────────────────────────────────────────────────────────────────
def isolation_forest_detector(df: pd.DataFrame,
                               contamination: float = 0.001) -> pd.Series:
    """
    Isolation Forest on [amount, hour_of_day].
    Returns boolean Series (True = anomaly).
    """
    df2 = df.copy()
    if "tx_time" in df2.columns:
        df2["hour"] = pd.to_datetime(df2["tx_time"]).dt.hour
    else:
        df2["hour"] = 12   # fallback

    X = df2[["amount", "hour"]].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    preds = clf.fit_predict(X_scaled)
    return pd.Series(preds == -1, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Mann-Whitney U Test
# ─────────────────────────────────────────────────────────────────────────────
def mann_whitney_test(df: pd.DataFrame,
                      n_bootstrap: int = 10_000,
                      seed: int = 42) -> Dict:
    """
    Two-sample Mann-Whitney U test comparing fraudulent vs. genuine amounts.
    Returns:
        u_stat, p_value, rank_biserial_r, ci_lower, ci_upper
    """
    fraud   = df[df["is_fraud"] == 1]["amount"].values
    genuine = df[df["is_fraud"] == 0]["amount"].values

    u_stat, p_value = scipy_stats.mannwhitneyu(fraud, genuine,
                                                alternative="greater")
    n1, n2 = len(fraud), len(genuine)
    # Rank-biserial effect size
    r = 1 - (2 * u_stat) / (n1 * n2)

    # 95 % bootstrap CI for the rank-biserial
    rng     = np.random.default_rng(seed)
    boot_rs = []
    for _ in range(n_bootstrap):
        s1 = rng.choice(fraud,   size=n1, replace=True)
        s2 = rng.choice(genuine, size=n2, replace=True)
        u_b, _ = scipy_stats.mannwhitneyu(s1, s2, alternative="greater")
        boot_rs.append(1 - (2 * u_b) / (n1 * n2))
    ci_lower, ci_upper = np.percentile(boot_rs, [2.5, 97.5])

    return {
        "u_stat"          : float(u_stat),
        "p_value"         : float(p_value),
        "rank_biserial_r" : float(r),
        "ci_lower"        : float(ci_lower),
        "ci_upper"        : float(ci_upper),
        "n_fraud"         : n1,
        "n_genuine"       : n2,
        "mean_fraud"      : float(fraud.mean()),
        "mean_genuine"    : float(genuine.mean()),
        "median_fraud"    : float(np.median(fraud)),
        "median_genuine"  : float(np.median(genuine)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. Bayes' Theorem
# ─────────────────────────────────────────────────────────────────────────────
def bayes_posterior(base_rate: float = 0.001,
                    sensitivity: float = 0.95,
                    specificity: float = 0.99) -> Dict:
    """
    P(Fraud | Alert) via Bayes' Theorem.

    Parameters
    ----------
    base_rate   : P(Fraud)
    sensitivity : P(Alert | Fraud)   — True Positive Rate
    specificity : P(No Alert | Genuine) — True Negative Rate → FPR = 1 - specificity

    Returns
    -------
    Dict with theoretical posterior and component probabilities.
    """
    p_fraud    = base_rate
    p_genuine  = 1 - base_rate
    fpr        = 1 - specificity

    p_alert_given_fraud   = sensitivity
    p_alert_given_genuine = fpr

    p_alert = (p_alert_given_fraud   * p_fraud
             + p_alert_given_genuine * p_genuine)

    posterior = (p_alert_given_fraud * p_fraud) / p_alert if p_alert > 0 else 0

    return {
        "base_rate"              : base_rate,
        "sensitivity"            : sensitivity,
        "specificity"            : specificity,
        "fpr"                    : fpr,
        "p_alert"                : p_alert,
        "posterior"              : posterior,
        "false_alarm_rate"       : 1 - posterior,
        "p_alert_given_fraud"    : p_alert_given_fraud,
        "p_alert_given_genuine"  : p_alert_given_genuine,
    }


def experimental_bayes(df: pd.DataFrame,
                        predictions: pd.Series) -> Dict:
    """
    Compute empirical posterior from actual predictions vs. is_fraud labels.
    """
    tp = int(((predictions == True) & (df["is_fraud"] == 1)).sum())
    fp = int(((predictions == True) & (df["is_fraud"] == 0)).sum())
    fn = int(((predictions == False) & (df["is_fraud"] == 1)).sum())
    tn = int(((predictions == False) & (df["is_fraud"] == 0)).sum())

    total_alerts = tp + fp
    posterior    = tp / total_alerts if total_alerts > 0 else 0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "total_alerts"    : total_alerts,
        "precision"       : posterior,
        "recall"          : tp / (tp + fn) if (tp + fn) > 0 else 0,
        "f1"              : (2 * tp) / (2 * tp + fp + fn) if (2*tp+fp+fn) > 0 else 0,
        "false_alarm_rate": fp / total_alerts if total_alerts > 0 else 0,
        "posterior"       : posterior,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. Unified Metrics for a Given Detector
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_detector(y_true: pd.Series, y_pred: pd.Series) -> Dict:
    """Wrapper returning confusion matrix + precision/recall/F1."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (cm.ravel() if cm.size == 4
                      else (cm[0, 0], 0, 0, cm[1, 1]))
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": prec, "recall": rec, "f1": f1,
        "total_flagged": int(tp + fp),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8. Precision-Recall sweep over Z-Score threshold
# ─────────────────────────────────────────────────────────────────────────────
def precision_recall_curve_zscore(df: pd.DataFrame,
                                   thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.arange(1.0, 6.1, 0.1)
    zscores = compute_zscores(df)
    y_true  = df["is_fraud"].astype(int)
    rows = []
    for t in thresholds:
        y_pred = (zscores > t).astype(int)
        m = evaluate_detector(y_true, y_pred)
        m["threshold"] = round(t, 2)
        rows.append(m)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# CLI runner
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = pd.read_csv(CLEAN_CSV, parse_dates=["tx_time"])
    print(f"Loaded {len(df):,} clean transactions "
          f"({int(df['is_fraud'].sum())} fraud).\n")

    # Z-Score
    z_flags = zscore_detector(df, threshold=3.0)
    z_met   = evaluate_detector(df["is_fraud"], z_flags)
    print(f"Z-Score (thr=3.0): TP={z_met['tp']}  FP={z_met['fp']}"
          f"  Prec={z_met['precision']:.3f}  Rec={z_met['recall']:.3f}")

    # IQR
    iqr_flags = iqr_detector(df)
    i_met     = evaluate_detector(df["is_fraud"], iqr_flags)
    print(f"IQR Rule          : TP={i_met['tp']}  FP={i_met['fp']}"
          f"  Prec={i_met['precision']:.3f}  Rec={i_met['recall']:.3f}")

    # Mann-Whitney
    mw = mann_whitney_test(df)
    print(f"\nMann-Whitney U : U={mw['u_stat']:.0f}  p={mw['p_value']:.4e}"
          f"  r={mw['rank_biserial_r']:.4f}"
          f"  95%CI=[{mw['ci_lower']:.4f}, {mw['ci_upper']:.4f}]")

    # Bayes
    bth = bayes_posterior(base_rate=0.001)
    print(f"\nBayesian posterior P(Fraud|Alert): {bth['posterior']:.4f}")
    print(f"False-alarm rate                : {bth['false_alarm_rate']:.4f}")
