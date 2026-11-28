"""
run_all.py  -  End-to-end pipeline: generate -> clean -> stats -> DSA -> Bayes.
JG University  |  BTech CSE  |  Project 16
"""

import os
import sys
import importlib.util

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))


def _run_module(name: str, path: str):
    print(f"\n{'='*60}")
    print(f"  Running: {name}")
    print(f"{'='*60}")
    spec   = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "main"):
        module.main()


def main():
    src = os.path.join(BASE, "src")

    _run_module("generate_data", os.path.join(src, "generate_data.py"))
    _run_module("db_setup",      os.path.join(src, "db_setup.py"))

    import pandas as pd
    clean_csv = os.path.join(BASE, "data", "clean_transactions.csv")
    df = pd.read_csv(clean_csv, parse_dates=["tx_time"])
    print(f"\nClean dataset: {len(df):,} rows, {int(df['is_fraud'].sum())} fraud.\n")

    from stats_models import (
        zscore_detector, iqr_detector, gaussian_detector,
        isolation_forest_detector, evaluate_detector,
        mann_whitney_test, bayes_posterior, experimental_bayes,
    )

    # --- Z-Score ---
    print("-- 1. Z-Score (sigma=3.0) --")
    z_flags = zscore_detector(df, threshold=3.0)
    m = evaluate_detector(df["is_fraud"], z_flags)
    print(f"   TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")
    print(f"   Precision={m['precision']:.4f}  Recall={m['recall']:.4f}  F1={m['f1']:.4f}")

    # --- IQR ---
    print("\n-- 2. IQR Rule (1.5xIQR) --")
    i_flags = iqr_detector(df)
    m = evaluate_detector(df["is_fraud"], i_flags)
    print(f"   TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")
    print(f"   Precision={m['precision']:.4f}  Recall={m['recall']:.4f}  F1={m['f1']:.4f}")

    # --- Gaussian ---
    print("\n-- 3. Gaussian Anomaly Model --")
    g_flags = gaussian_detector(df)
    m = evaluate_detector(df["is_fraud"], g_flags)
    print(f"   TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")
    print(f"   Precision={m['precision']:.4f}  Recall={m['recall']:.4f}  F1={m['f1']:.4f}")

    # --- Isolation Forest ---
    print("\n-- 4. Isolation Forest --")
    if_flags = isolation_forest_detector(df)
    m = evaluate_detector(df["is_fraud"], if_flags)
    print(f"   TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")
    print(f"   Precision={m['precision']:.4f}  Recall={m['recall']:.4f}  F1={m['f1']:.4f}")

    # --- Mann-Whitney ---
    print("\n-- 5. Mann-Whitney U Test --")
    mw = mann_whitney_test(df)
    print(f"   U-stat           : {mw['u_stat']:.0f}")
    print(f"   p-value          : {mw['p_value']:.4e}")
    print(f"   Rank-biserial r  : {mw['rank_biserial_r']:.4f}")
    print(f"   95% Bootstrap CI : [{mw['ci_lower']:.4f}, {mw['ci_upper']:.4f}]")
    print(f"   Mean fraud (Rs)  : {mw['mean_fraud']:>10,.2f}")
    print(f"   Mean genuine (Rs): {mw['mean_genuine']:>10,.2f}")

    # --- Bayes ---
    print("\n-- 6. Bayesian Analysis (base rate=0.1%) --")
    bth = bayes_posterior(base_rate=0.001)
    print(f"   Theoretical P(Fraud|Alert) : {bth['posterior']:.6f}")
    print(f"   Theoretical false-alarm    : {bth['false_alarm_rate']*100:.2f}%")
    bexp = experimental_bayes(df, z_flags)
    print(f"   Experimental posterior     : {bexp['posterior']:.6f}")
    print(f"   Experimental false-alarm   : {bexp['false_alarm_rate']*100:.2f}%")

    # --- DSA Streaming ---
    print("\n-- 7. DSA Streaming Monitor --")
    from dsa_streaming import warm_up_monitor
    monitor = warm_up_monitor(df)
    risks   = monitor.top_risks()
    print(f"   Top-5 risks (heap size={len(risks)}):")
    for e in risks[:5]:
        flag = "FLAGGED" if e["flagged"] else "ok"
        print(f"   [{flag}]  {e['tx_id']}  Rs{e['amount']:>10,.2f}  Z={e['z_score']:.3f}")

    # --- Theory vs Experiment ---
    print("\n-- 8. Theory vs Experiment (base-rate sweep) --")
    print(f"   {'Base Rate':>12}  {'Posterior':>12}  {'False-Alarm%':>13}")
    for br in [0.001, 0.005, 0.01, 0.05]:
        b = bayes_posterior(base_rate=br)
        print(f"   {br*100:>11.3f}%  {b['posterior']:>12.6f}  {b['false_alarm_rate']*100:>12.2f}%")

    print(f"\n{'='*60}")
    print("  run_all.py pipeline COMPLETE.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
