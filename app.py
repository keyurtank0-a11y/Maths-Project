"""
app.py  —  UPI Sentinel | Fraud & Anomaly Detection Engine
JG University · BTech CSE · Project 16
Fintech-grade Streamlit dashboard inspired by Stripe Radar / Razorpay Thirdwatch
"""

import os, sys, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sqlite3
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from stats_models import (
    zscore_detector, iqr_detector, gaussian_detector,
    isolation_forest_detector, evaluate_detector,
    compute_zscores, bayes_posterior, experimental_bayes,
    precision_recall_curve_zscore
)
from dsa_streaming import StreamingFraudMonitor, warm_up_monitor

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UPI Sentinel | Fraud & Anomaly Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Root palette ── */
:root {
  --bg-primary:   #0F172A;
  --bg-card:      #1E293B;
  --bg-card2:     #0F172A;
  --border:       #334155;
  --accent-green: #10B981;
  --accent-red:   #EF4444;
  --accent-cyan:  #38BDF8;
  --accent-amber: #F59E0B;
  --accent-purple:#A78BFA;
  --text-primary: #F1F5F9;
  --text-muted:   #94A3B8;
}

/* ── App shell ── */
.stApp { background: var(--bg-primary); color: var(--text-primary); }
[data-testid="stHeader"] { background: var(--bg-primary); }
.block-container { padding: 1rem 2rem 3rem; }

/* ── Hero banner ── */
.hero-banner {
  background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 50%, #0F172A 100%);
  border: 1px solid #1E3A8A;
  border-radius: 16px;
  padding: 2rem 2.5rem;
  margin-bottom: 1.5rem;
  position: relative;
  overflow: hidden;
}
.hero-banner::before {
  content: '';
  position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: linear-gradient(90deg, #10B981, #38BDF8, #A78BFA, #EF4444);
}
.hero-title {
  font-size: 2.4rem; font-weight: 800; letter-spacing: -0.5px;
  background: linear-gradient(135deg, #38BDF8, #10B981);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  margin: 0;
}
.hero-subtitle { color: #94A3B8; font-size: 1rem; margin-top: 0.3rem; }
.hero-badges { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 1rem; }
.badge {
  padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.75rem;
  font-weight: 600; letter-spacing: 0.5px;
}
.badge-green { background: #064E3B; color: #10B981; border: 1px solid #10B981; }
.badge-cyan  { background: #0C2340; color: #38BDF8; border: 1px solid #38BDF8; }
.badge-purple{ background: #2D1B69; color: #A78BFA; border: 1px solid #A78BFA; }
.badge-amber { background: #451A03; color: #F59E0B; border: 1px solid #F59E0B; }
.status-pill {
  display: inline-flex; align-items: center; gap: 0.4rem;
  background: #064E3B; color: #10B981; border: 1px solid #10B981;
  padding: 0.35rem 1rem; border-radius: 20px; font-weight: 700;
  font-size: 0.8rem; letter-spacing: 0.5px;
}
.pulse { width: 8px; height: 8px; border-radius: 50%;
         background: #10B981; animation: pulse 1.5s infinite; }
@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50%       { opacity: 0.5; transform: scale(1.4); }
}

/* ── KPI cards ── */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.5rem; }
.kpi-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px; padding: 1.2rem 1.4rem;
  position: relative; overflow: hidden;
}
.kpi-card::after {
  content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
}
.kpi-card.green::after { background: var(--accent-green); }
.kpi-card.red::after   { background: var(--accent-red); }
.kpi-card.cyan::after  { background: var(--accent-cyan); }
.kpi-card.amber::after { background: var(--accent-amber); }
.kpi-label { color: var(--text-muted); font-size: 0.75rem;
              font-weight: 600; letter-spacing: 0.8px; text-transform: uppercase; }
.kpi-value { font-size: 2rem; font-weight: 800; margin: 0.3rem 0 0.2rem; }
.kpi-green { color: var(--accent-green); }
.kpi-red   { color: var(--accent-red);   }
.kpi-cyan  { color: var(--accent-cyan);  }
.kpi-amber { color: var(--accent-amber); }
.kpi-delta { font-size: 0.78rem; color: var(--text-muted); }

/* ── Section header ── */
.section-header {
  font-size: 1.1rem; font-weight: 700; color: var(--accent-cyan);
  letter-spacing: 0.3px; margin: 1.5rem 0 0.8rem;
  padding-bottom: 0.4rem; border-bottom: 1px solid var(--border);
}

/* ── SQL output table ── */
.sql-block {
  background: #0A0F1E; border: 1px solid #1E293B; border-radius: 8px;
  padding: 1rem; font-family: 'Courier New', monospace;
  font-size: 0.8rem; color: #7DD3FC; overflow-x: auto;
}

/* ── Verdict cards ── */
.verdict-genuine {
  background: linear-gradient(135deg, #064E3B, #065F46);
  border: 2px solid #10B981; border-radius: 16px;
  padding: 2rem; text-align: center;
}
.verdict-fraud {
  background: linear-gradient(135deg, #450A0A, #7F1D1D);
  border: 2px solid #EF4444; border-radius: 16px;
  padding: 2rem; text-align: center;
}
.verdict-title { font-size: 2rem; font-weight: 900; letter-spacing: 1px; }
.verdict-genuine .verdict-title { color: #10B981; }
.verdict-fraud   .verdict-title { color: #EF4444; }
.verdict-sub { font-size: 0.95rem; color: #CBD5E1; margin-top: 0.5rem; }

/* ── Risk leaderboard ── */
.risk-row {
  display: flex; justify-content: space-between; align-items: center;
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.7rem 1rem; margin-bottom: 0.4rem;
}
.risk-rank { color: var(--accent-amber); font-weight: 700; min-width: 2rem; }
.risk-id   { color: var(--text-muted);   font-size: 0.85rem; }
.risk-amt  { color: var(--accent-cyan);  font-weight: 700; }
.risk-z    { color: var(--accent-red);   font-weight: 700; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.5rem; border-bottom: 1px solid var(--border);
  background: transparent; padding-bottom: 0.5rem;
}
.stTabs [data-baseweb="tab"] {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.5rem 1.2rem;
  color: var(--text-muted); font-weight: 600;
}
.stTabs [aria-selected="true"] {
  background: #1E3A5F; border-color: var(--accent-cyan);
  color: var(--accent-cyan);
}

/* ── Slider & select overrides ── */
.stSlider > div > div { color: var(--accent-cyan); }
div[data-testid="stMetricValue"] { color: var(--accent-cyan); }

/* ── Dataframe ── */
.stDataFrame { border: 1px solid var(--border); border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Data loading (cached)
# ══════════════════════════════════════════════════════════════════════════════
BASE = os.path.dirname(__file__)

@st.cache_data(show_spinner=False)
def load_data():
    csv = os.path.join(BASE, "data", "clean_transactions.csv")
    df  = pd.read_csv(csv, parse_dates=["tx_time"])
    df["hour"] = df["tx_time"].dt.hour
    return df

@st.cache_resource(show_spinner=False)
def get_monitor(threshold=3.0):
    df = load_data()
    return warm_up_monitor(df, threshold=threshold, top_k=15)

@st.cache_data(show_spinner=False)
def get_pr_curve():
    return precision_recall_curve_zscore(load_data())

def run_query(sql: str) -> pd.DataFrame:
    db = os.path.join(BASE, "data", "fraud_detection.db")
    with sqlite3.connect(db) as conn:
        return pd.read_sql_query(sql, conn)

PLOTLY_TRANSPARENT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94A3B8"),
)
GRID_STYLE = dict(gridcolor="#1E293B", zerolinecolor="#1E293B")


# ══════════════════════════════════════════════════════════════════════════════
# Hero Banner
# ══════════════════════════════════════════════════════════════════════════════
df = load_data()
n_fraud   = int(df["is_fraud"].sum())
n_total   = len(df)
base_rate = n_fraud / n_total * 100

st.markdown(f"""
<div class="hero-banner">
  <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:1rem;">
    <div>
      <h1 class="hero-title">🛡️ UPI Sentinel</h1>
      <div class="hero-subtitle">
        Fraud &amp; Anomaly Detection Engine · JG University · BTech CSE · Project 16
      </div>
      <div class="hero-badges" style="margin-top:0.9rem;">
        <span class="badge badge-cyan">SQLite Windowing</span>
        <span class="badge badge-purple">O(1) Sliding Window (deque)</span>
        <span class="badge badge-amber">Min-Heap Top-K</span>
        <span class="badge badge-cyan">Bayesian Inference</span>
        <span class="badge badge-green">Mann-Whitney U Test</span>
        <span class="badge badge-purple">Isolation Forest</span>
      </div>
    </div>
    <div style="text-align:right;">
      <div class="status-pill">
        <div class="pulse"></div>
        SYSTEM ONLINE
      </div>
      <div style="color:#94A3B8; font-size:0.8rem; margin-top:0.5rem;">
        BASE RATE: {base_rate:.2f}% | DATASET: {n_total:,} TXN
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# KPI Cards
# ══════════════════════════════════════════════════════════════════════════════
zscores    = compute_zscores(df)
opt_thresh = 3.0
z_flags    = zscores > opt_thresh
bth        = bayes_posterior(base_rate=0.001)

st.markdown(f"""
<div class="kpi-grid">
  <div class="kpi-card cyan">
    <div class="kpi-label">Total Transactions</div>
    <div class="kpi-value kpi-cyan">{n_total:,}</div>
    <div class="kpi-delta">↑ 20,000 generated · 500 customers · seed=42</div>
  </div>
  <div class="kpi-card red">
    <div class="kpi-label">Verified Fraud Cases</div>
    <div class="kpi-value kpi-red">{n_fraud}</div>
    <div class="kpi-delta">↗ Exact 0.10% base rate · 3 archetypes</div>
  </div>
  <div class="kpi-card amber">
    <div class="kpi-label">Optimal Z-Threshold</div>
    <div class="kpi-value kpi-amber">σ = {opt_thresh:.1f}</div>
    <div class="kpi-delta">↑ Flagged: {int(z_flags.sum()):,} transactions</div>
  </div>
  <div class="kpi-card green">
    <div class="kpi-label">Bayes False-Alarm Rate</div>
    <div class="kpi-value kpi-green">{bth['false_alarm_rate']*100:.1f}%</div>
    <div class="kpi-delta">↓ At 0.1% base rate · 99% specificity</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Navigation Tabs
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Executive Overview & EDA",
    "🎚️ Threshold & Error Trade-Off Lab",
    "🧠 Bayes' Theorem & Base-Rate Paradox",
    "⚡ Live Transaction Simulator",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Executive Overview & EDA
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Transaction Amount Distribution: Genuine vs. Fraud</div>',
                unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        # Violin / Box chart
        df_plot = df.copy()
        df_plot["label"] = df_plot["is_fraud"].map({0: "Genuine ✓", 1: "Fraud 🚨"})
        fig_vio = go.Figure()
        for label, color in [("Genuine ✓", "#10B981"), ("Fraud 🚨", "#EF4444")]:
            sub = df_plot[df_plot["label"] == label]["amount"]
            fig_vio.add_trace(go.Violin(
                y=np.log10(sub + 1),
                name=label,
                box_visible=True,
                meanline_visible=True,
                fillcolor=color,
                opacity=0.5,
                line_color=color,
                hovertemplate="log₁₀(₹+1): %{y:.2f}<extra>" + label + "</extra>",
            ))
        fig_vio.update_layout(
            **PLOTLY_TRANSPARENT,
            yaxis=dict(title="log₁₀(Amount + 1)", **GRID_STYLE),
            xaxis=dict(**GRID_STYLE),
            legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0)"),
            height=380, margin=dict(l=10, r=10, t=10, b=10),
            violingap=0.1, violinmode="group",
        )
        st.plotly_chart(fig_vio, use_container_width=True)

    with col_right:
        # Merchant category breakdown
        cat_counts = (df.groupby(["merchant_category", "is_fraud"])
                        .size().reset_index(name="count"))
        cat_counts["label"] = cat_counts["is_fraud"].map({0: "Genuine", 1: "Fraud"})
        fig_bar = px.bar(
            cat_counts, x="merchant_category", y="count", color="label",
            color_discrete_map={"Genuine": "#10B981", "Fraud": "#EF4444"},
            barmode="stack",
        )
        fig_bar.update_layout(
            **PLOTLY_TRANSPARENT,
            xaxis=dict(tickangle=-45, title="", **GRID_STYLE),
            yaxis=dict(title="Count", **GRID_STYLE),
            legend=dict(title="", bgcolor="rgba(0,0,0,0)"),
            height=380, margin=dict(l=10, r=10, t=10, b=80),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Hour-of-day heatmap
    st.markdown('<div class="section-header">Transaction Hour Heatmap</div>',
                unsafe_allow_html=True)
    hour_fraud   = df[df["is_fraud"] == 1].groupby("hour").size().reindex(range(24), fill_value=0)
    hour_genuine = df[df["is_fraud"] == 0].groupby("hour").size().reindex(range(24), fill_value=0)
    fig_hour = go.Figure()
    fig_hour.add_trace(go.Bar(
        x=list(range(24)), y=hour_genuine.values,
        name="Genuine", marker_color="#10B981", opacity=0.8,
    ))
    fig_hour.add_trace(go.Bar(
        x=list(range(24)), y=hour_fraud.values * 15,  # scale for visibility
        name="Fraud × 15", marker_color="#EF4444", opacity=0.9,
    ))
    fig_hour.update_layout(
        **PLOTLY_TRANSPARENT,
        xaxis=dict(title="Hour of Day (0–23)", tickmode="linear", **GRID_STYLE),
        yaxis=dict(title="Transaction Count", **GRID_STYLE),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        barmode="overlay", height=280,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_hour, use_container_width=True)

    # Z-Score histogram
    st.markdown('<div class="section-header">Z-Score Distribution</div>',
                unsafe_allow_html=True)
    z_genuine = zscores[df["is_fraud"] == 0]
    z_fraud   = zscores[df["is_fraud"] == 1]
    fig_z = go.Figure()
    fig_z.add_trace(go.Histogram(
        x=z_genuine, name="Genuine", nbinsx=100,
        marker_color="#10B981", opacity=0.6,
        hovertemplate="Z=%{x:.2f}<br>Count=%{y}<extra>Genuine</extra>",
    ))
    fig_z.add_trace(go.Histogram(
        x=z_fraud, name="Fraud", nbinsx=20,
        marker_color="#EF4444", opacity=0.9,
        hovertemplate="Z=%{x:.2f}<br>Count=%{y}<extra>Fraud</extra>",
    ))
    fig_z.add_vline(x=3.0, line_dash="dash", line_color="#F59E0B",
                    annotation_text="σ=3 threshold", annotation_font_color="#F59E0B")
    fig_z.update_layout(
        **PLOTLY_TRANSPARENT,
        xaxis=dict(title="Z-Score", range=[-3, 15], **GRID_STYLE),
        yaxis=dict(title="Count", **GRID_STYLE),
        barmode="overlay", height=280,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_z, use_container_width=True)

    # ── Live SQL Query Viewer ──────────────────────────────────────────────
    st.markdown('<div class="section-header">🗄️ Live SQL Window Function Query Viewer</div>',
                unsafe_allow_html=True)

    sql_queries = {
        "1 · Rolling 5-TX Moving Average per Customer": """
            SELECT tx_id, customer_id, tx_time, amount,
              ROUND(AVG(amount) OVER (
                PARTITION BY customer_id ORDER BY tx_time
                ROWS BETWEEN 4 PRECEDING AND CURRENT ROW), 2) AS rolling_avg_5tx,
              is_fraud
            FROM transactions
            ORDER BY customer_id, tx_time LIMIT 100""",
        "2 · Minutes Gap Between Consecutive Transactions": """
            SELECT tx_id, customer_id, tx_time, amount,
              ROUND((JULIANDAY(tx_time) - JULIANDAY(
                LAG(tx_time) OVER (PARTITION BY customer_id ORDER BY tx_time)
              )) * 1440.0, 2) AS minutes_since_last_tx,
              is_fraud
            FROM transactions ORDER BY customer_id, tx_time LIMIT 100""",
        "3 · 24-Hour Transaction Velocity per Customer": """
            SELECT tx_id, customer_id, tx_time, amount,
              COUNT(*) OVER (
                PARTITION BY customer_id ORDER BY JULIANDAY(tx_time)
                RANGE BETWEEN 1.0 PRECEDING AND CURRENT ROW) AS tx_velocity_24h,
              is_fraud
            FROM transactions ORDER BY customer_id, tx_time LIMIT 100""",
        "4 · % Deviation from Customer Mean Amount": """
            SELECT t.tx_id, t.customer_id, t.amount,
              ROUND(((t.amount - AVG(t.amount) OVER (PARTITION BY t.customer_id)) /
                NULLIF(AVG(t.amount) OVER (PARTITION BY t.customer_id), 0)) * 100.0, 2)
                AS pct_deviation_from_mean,
              t.is_fraud
            FROM transactions t
            ORDER BY ABS(pct_deviation_from_mean) DESC LIMIT 100""",
        "5 · DENSE_RANK Top-3 Transactions per Customer": """
            SELECT * FROM (
              SELECT tx_id, customer_id, tx_time, amount, merchant_category, is_fraud,
                DENSE_RANK() OVER (PARTITION BY customer_id ORDER BY amount DESC) AS amount_rank
              FROM transactions) ranked
            WHERE amount_rank <= 3
            ORDER BY customer_id, amount_rank LIMIT 100""",
    }

    selected_q = st.selectbox("Select SQL Query:", list(sql_queries.keys()),
                               key="sql_selector")
    if st.button("▶ Run Query", key="run_sql"):
        with st.spinner("Executing…"):
            try:
                result_df = run_query(sql_queries[selected_q])
                st.dataframe(result_df.style.set_properties(
                    **{"background-color": "#1E293B", "color": "#F1F5F9"}
                ), use_container_width=True, height=320)
            except Exception as e:
                st.error(f"Query error: {e}")
    else:
        st.markdown(f'<div class="sql-block">{sql_queries[selected_q].strip()}</div>',
                    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Threshold & Error Trade-Off Lab
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Detection Method & Threshold Controls</div>',
                unsafe_allow_html=True)

    ctrl_col, _, viz_col = st.columns([1, 0.05, 2])

    with ctrl_col:
        method = st.selectbox(
            "Detection Method",
            ["Z-Score", "IQR Rule", "Gaussian Model", "Isolation Forest"],
            key="method_sel",
        )
        threshold_z = st.slider("Z-Score Threshold (σ)", 1.5, 5.0, 3.0, 0.1,
                                 key="thresh_slider",
                                 help="Only used for Z-Score method")

        @st.cache_data(show_spinner=False)
        def get_flags(method, threshold):
            d = load_data()
            if method == "Z-Score":
                return zscore_detector(d, threshold=threshold)
            elif method == "IQR Rule":
                return iqr_detector(d)
            elif method == "Gaussian Model":
                return gaussian_detector(d)
            else:
                return isolation_forest_detector(d)

        flags = get_flags(method, threshold_z)
        met   = evaluate_detector(df["is_fraud"], flags)

        st.markdown(f"""
        <br>
        <div class="kpi-card green" style="margin-bottom:0.6rem;">
          <div class="kpi-label">Precision</div>
          <div class="kpi-value kpi-green">{met['precision']*100:.1f}%</div>
          <div class="kpi-delta">TP / (TP + FP)</div>
        </div>
        <div class="kpi-card red">
          <div class="kpi-label">Recall (Sensitivity)</div>
          <div class="kpi-value kpi-red">{met['recall']*100:.1f}%</div>
          <div class="kpi-delta">TP / (TP + FN)</div>
        </div>
        """, unsafe_allow_html=True)

        avg_fraud_loss  = df[df["is_fraud"] == 1]["amount"].mean()
        avg_inv_cost    = df[df["is_fraud"] == 0]["amount"].mean() * 0.02
        type2_cost      = met["fn"] * avg_fraud_loss
        type1_cost      = met["fp"] * avg_inv_cost
        st.markdown(f"""
        <br>
        <div style="background:#1E293B; border:1px solid #334155;
                    border-radius:10px; padding:1rem; font-size:0.85rem;">
          <div style="color:#94A3B8; text-transform:uppercase;
                      font-size:0.7rem; letter-spacing:1px; margin-bottom:0.6rem;">
            Financial Impact
          </div>
          <div style="display:flex; justify-content:space-between; margin:0.3rem 0;">
            <span style="color:#94A3B8;">Type I (False Alarms)</span>
            <span style="color:#F59E0B; font-weight:700;">₹{type1_cost:,.0f}</span>
          </div>
          <div style="display:flex; justify-content:space-between; margin:0.3rem 0;">
            <span style="color:#94A3B8;">Type II (Missed Fraud)</span>
            <span style="color:#EF4444; font-weight:700;">₹{type2_cost:,.0f}</span>
          </div>
          <div style="display:flex; justify-content:space-between; margin:0.3rem 0;
                      border-top:1px solid #334155; padding-top:0.4rem;">
            <span style="color:#F1F5F9; font-weight:700;">Total Risk Exposure</span>
            <span style="color:#EF4444; font-weight:700;">₹{type1_cost+type2_cost:,.0f}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with viz_col:
        # Confusion matrix heatmap
        cm_data = [[met["tn"], met["fp"]], [met["fn"], met["tp"]]]
        fig_cm = go.Figure(go.Heatmap(
            z=cm_data,
            x=["Predicted: Genuine", "Predicted: Fraud"],
            y=["Actual: Genuine", "Actual: Fraud"],
            colorscale=[[0, "#0F172A"], [0.5, "#1E3A5F"], [1, "#38BDF8"]],
            showscale=False,
            text=[[f"TN<br>{met['tn']:,}", f"FP<br>{met['fp']:,}"],
                  [f"FN<br>{met['fn']:,}", f"TP<br>{met['tp']:,}"]],
            texttemplate="%{text}",
            textfont={"size": 18, "color": "white"},
            hovertemplate="%{text}<extra></extra>",
        ))
        fig_cm.update_layout(
            **PLOTLY_TRANSPARENT,
            height=320, margin=dict(l=10, r=10, t=30, b=10),
            xaxis=dict(side="bottom"),
            title=dict(text=f"Confusion Matrix — {method}", font_color="#38BDF8", x=0.5),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        # Precision-Recall curve (Z-Score sweep)
        pr_df = get_pr_curve()
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(
            x=pr_df["recall"], y=pr_df["precision"],
            mode="lines+markers",
            line=dict(color="#38BDF8", width=2),
            marker=dict(size=4, color="#38BDF8"),
            customdata=pr_df["threshold"],
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<br>σ=%{customdata:.1f}<extra></extra>",
            name="Z-Score PR Curve",
        ))
        # Highlight current threshold
        row_sel = pr_df[pr_df["threshold"] == round(threshold_z, 1)]
        if not row_sel.empty:
            fig_pr.add_trace(go.Scatter(
                x=row_sel["recall"], y=row_sel["precision"],
                mode="markers", marker=dict(size=14, color="#F59E0B",
                                             symbol="star"),
                name=f"σ={threshold_z:.1f}",
                hovertemplate=f"Selected σ={threshold_z:.1f}<br>Recall=%{{x:.3f}}<br>Prec=%{{y:.3f}}<extra></extra>",
            ))
        fig_pr.update_layout(
            **PLOTLY_TRANSPARENT,
            xaxis=dict(title="Recall (TPR)", range=[0, 1], **GRID_STYLE),
            yaxis=dict(title="Precision", range=[0, 1], **GRID_STYLE),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            height=320, margin=dict(l=10, r=10, t=10, b=10),
            title=dict(text="Precision–Recall Trade-Off (Z-Score Sweep)",
                       font_color="#38BDF8", x=0.5),
        )
        st.plotly_chart(fig_pr, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Bayes' Theorem & Base-Rate Paradox
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Base-Rate Paradox: Why 99% Accuracy Still Fails at 0.1%</div>',
                unsafe_allow_html=True)

    bayes_col, funnel_col = st.columns([1, 1])

    with bayes_col:
        base_rate_pct = st.slider(
            "Fraud Base Rate (%)", 0.05, 5.0, 0.10, 0.05, key="base_rate_slider",
            help="Adjust to see how base rate changes the posterior probability",
        )
        sens = st.slider("Sensitivity (True Positive Rate)", 0.80, 0.999, 0.95, 0.005)
        spec = st.slider("Specificity (True Negative Rate)", 0.80, 0.999, 0.99, 0.005)

        br = base_rate_pct / 100
        b  = bayes_posterior(base_rate=br, sensitivity=sens, specificity=spec)
        bexp_z = experimental_bayes(df, zscore_detector(df, threshold=3.0))

        st.markdown(f"""
        <div style="background:#1E293B; border:1px solid #334155;
                    border-radius:12px; padding:1.4rem; margin-top:1rem;">
          <div style="color:#38BDF8; font-weight:700; font-size:1rem;
                      margin-bottom:1rem; letter-spacing:0.5px;">
            Bayes' Theorem — P(Fraud | Alert)
          </div>
          <div style="font-family:'Courier New'; font-size:0.85rem;
                      color:#7DD3FC; background:#0F172A;
                      border-radius:8px; padding:1rem; margin-bottom:1rem; line-height:1.8;">
            P(F) = {br:.4f} &nbsp;&nbsp; (base rate)<br>
            P(Alert|F)   = {sens:.3f} &nbsp; (sensitivity)<br>
            P(Alert|¬F)  = {b['fpr']:.3f} &nbsp; (FPR = 1−specificity)<br>
            ───────────────────────────────<br>
            P(Alert)     = {b['p_alert']:.6f}<br>
            P(F|Alert)   = <span style="color:#10B981; font-weight:800; font-size:1.1rem;">{b['posterior']:.6f}</span>
          </div>
          <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.8rem;">
            <div style="background:#064E3B; border:1px solid #10B981;
                        border-radius:8px; padding:0.9rem; text-align:center;">
              <div style="color:#10B981; font-size:0.7rem; letter-spacing:1px;
                          text-transform:uppercase;">Posterior P(F|Alert)</div>
              <div style="color:#10B981; font-size:1.8rem; font-weight:800;">
                {b['posterior']*100:.2f}%
              </div>
            </div>
            <div style="background:#450A0A; border:1px solid #EF4444;
                        border-radius:8px; padding:0.9rem; text-align:center;">
              <div style="color:#EF4444; font-size:0.7rem; letter-spacing:1px;
                          text-transform:uppercase;">False-Alarm Rate</div>
              <div style="color:#EF4444; font-size:1.8rem; font-weight:800;">
                {b['false_alarm_rate']*100:.2f}%
              </div>
            </div>
          </div>
          <div style="margin-top:1rem; padding-top:1rem; border-top:1px solid #334155;">
            <div style="color:#94A3B8; font-size:0.75rem; font-weight:700;
                        text-transform:uppercase; letter-spacing:1px;">
              Experimental (Z-Score σ=3.0)
            </div>
            <div style="display:flex; justify-content:space-between;
                        margin-top:0.5rem; font-size:0.9rem;">
              <span style="color:#94A3B8;">Posterior:</span>
              <span style="color:#10B981; font-weight:700;">{bexp_z['posterior']*100:.2f}%</span>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.9rem;">
              <span style="color:#94A3B8;">False-Alarm:</span>
              <span style="color:#EF4444; font-weight:700;">{bexp_z['false_alarm_rate']*100:.2f}%</span>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with funnel_col:
        # Funnel chart: 1000 transactions → alerts → true fraud vs. false alarms
        N_DEMO = 1000
        n_fraud_demo   = int(N_DEMO * br)
        n_genuine_demo = N_DEMO - n_fraud_demo
        alerts_fraud   = int(n_fraud_demo * sens)
        alerts_genuine = int(n_genuine_demo * b["fpr"])
        total_alerts   = alerts_fraud + alerts_genuine

        fig_funnel = go.Figure(go.Funnel(
            y=["1,000 Transactions", "Triggered Alerts", "True Fraud", "False Alarms"],
            x=[1000, total_alerts, alerts_fraud, alerts_genuine],
            textinfo="value+percent previous",
            connector={"line": {"color": "#1E293B", "width": 2}},
            marker=dict(color=["#1E3A5F", "#F59E0B", "#10B981", "#EF4444"]),
        ))
        fig_funnel.update_layout(
            **PLOTLY_TRANSPARENT,
            height=380, margin=dict(l=10, r=10, t=10, b=10),
            title=dict(text=f"Alert Funnel at {base_rate_pct:.2f}% Base Rate",
                       font_color="#38BDF8", x=0.5),
        )
        st.plotly_chart(fig_funnel, use_container_width=True)

        # Base-rate sweep line chart
        brs   = np.linspace(0.0005, 0.05, 100)
        posts = [bayes_posterior(base_rate=x, sensitivity=sens, specificity=spec)["posterior"]
                 for x in brs]
        fas   = [1 - p for p in posts]

        fig_sweep = go.Figure()
        fig_sweep.add_trace(go.Scatter(
            x=brs * 100, y=posts, mode="lines",
            name="Posterior P(F|Alert)", line=dict(color="#10B981", width=2),
        ))
        fig_sweep.add_trace(go.Scatter(
            x=brs * 100, y=fas, mode="lines",
            name="False-Alarm Rate", line=dict(color="#EF4444", width=2),
        ))
        fig_sweep.add_vline(x=base_rate_pct, line_dash="dash",
                            line_color="#38BDF8",
                            annotation_text=f"{base_rate_pct:.2f}%",
                            annotation_font_color="#38BDF8")
        fig_sweep.update_layout(
            **PLOTLY_TRANSPARENT,
            xaxis=dict(title="Base Rate (%)", **GRID_STYLE),
            yaxis=dict(title="Probability", range=[0, 1], **GRID_STYLE),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            height=280, margin=dict(l=10, r=10, t=10, b=10),
            title=dict(text="Posterior vs. False-Alarm Rate as Base Rate Varies",
                       font_color="#38BDF8", x=0.5),
        )
        st.plotly_chart(fig_sweep, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Live Transaction Simulator
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">⚡ Simulate an Incoming UPI Payment</div>',
                unsafe_allow_html=True)

    sim_left, sim_right = st.columns([1, 1])

    with sim_left:
        # Customer selector
        all_customers = sorted(df["customer_id"].unique())
        selected_cid  = st.selectbox("Customer ID", all_customers, key="cid_sel")

        cust_data     = df[df["customer_id"] == selected_cid]
        cust_mean     = cust_data["amount"].mean()
        cust_std      = cust_data["amount"].std()
        cust_tx_count = len(cust_data)

        st.markdown(f"""
        <div style="background:#1E293B; border:1px solid #334155;
                    border-radius:10px; padding:1rem; margin:0.5rem 0 1rem;">
          <div style="color:#38BDF8; font-weight:700; font-size:0.85rem;
                      letter-spacing:0.5px; margin-bottom:0.6rem;">
            Customer Historical Profile
          </div>
          <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:0.5rem;">
            <div style="text-align:center;">
              <div style="color:#94A3B8; font-size:0.7rem;">Mean Amount</div>
              <div style="color:#10B981; font-weight:700;">₹{cust_mean:,.0f}</div>
            </div>
            <div style="text-align:center;">
              <div style="color:#94A3B8; font-size:0.7rem;">Std Dev</div>
              <div style="color:#38BDF8; font-weight:700;">₹{cust_std:,.0f}</div>
            </div>
            <div style="text-align:center;">
              <div style="color:#94A3B8; font-size:0.7rem;">TX Count</div>
              <div style="color:#F59E0B; font-weight:700;">{cust_tx_count}</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        sim_amount = st.number_input(
            "Transaction Amount (₹)", min_value=1.0,
            max_value=500_000.0, value=float(round(cust_mean, 0)),
            step=10.0, key="sim_amount",
        )
        sim_hour   = st.slider("Transaction Hour (0 = midnight)", 0, 23, 13,
                                key="sim_hour")
        sim_thresh = st.slider("Z-Score Alert Threshold (σ)", 1.5, 5.0, 3.0, 0.1,
                                key="sim_thresh")

        # Preset buttons
        st.markdown("**Quick Presets:**")
        preset_cols = st.columns(2)
        with preset_cols[0]:
            if st.button("☕ Normal Chai ₹60", key="preset_chai"):
                st.session_state["sim_amount"]  = 60.0
                st.session_state["sim_hour"]    = 10
                st.rerun()
        with preset_cols[1]:
            if st.button("🚨 3 AM Transfer ₹48,500", key="preset_fraud"):
                st.session_state["sim_amount"]  = 48500.0
                st.session_state["sim_hour"]    = 3
                st.rerun()

        analyze_btn = st.button("🔍 Analyze Transaction", type="primary",
                                 key="analyze_btn", use_container_width=True)

    with sim_right:
        if analyze_btn:
            # Warm up monitor for this customer
            monitor = StreamingFraudMonitor(window_size=20,
                                             threshold=sim_thresh,
                                             top_k=15)
            # Feed customer history
            cust_hist = cust_data.sort_values("tx_time")
            for _, row in cust_hist.iterrows():
                monitor.process(row["tx_id"], row["customer_id"],
                                 float(row["amount"]))

            # Analyze new transaction
            new_tx_id = "TXN_LIVE_001"
            result    = monitor.process(new_tx_id, selected_cid, float(sim_amount))

            z    = result["z_score"]
            mean = result["window_mean"]
            std  = result["window_std"]

            # Late-night risk flag
            late_night = sim_hour in [0, 1, 2, 3, 4]
            flagged    = result["flagged"] or (late_night and z is not None and z > 2.0)

            if flagged:
                st.markdown(f"""
                <div class="verdict-fraud">
                  <div style="font-size:3rem;">🚨</div>
                  <div class="verdict-title">FRAUD BLOCKED</div>
                  <div class="verdict-sub">Transaction flagged as high-risk anomaly</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="verdict-genuine">
                  <div style="font-size:3rem;">✅</div>
                  <div class="verdict-title">GENUINE APPROVED</div>
                  <div class="verdict-sub">Transaction within normal behavior bounds</div>
                </div>
                """, unsafe_allow_html=True)

            # Z-Score breakdown
            st.markdown(f"""
            <div style="background:#1E293B; border:1px solid #334155;
                        border-radius:10px; padding:1rem; margin-top:1rem;">
              <div style="color:#38BDF8; font-weight:700; font-size:0.85rem;
                          margin-bottom:0.8rem; letter-spacing:0.5px;">
                Z-Score Breakdown
              </div>
              <div style="font-family:'Courier New'; font-size:0.85rem;
                          color:#7DD3FC; line-height:2;">
                Amount:       ₹{sim_amount:>12,.2f}<br>
                Window Mean:  ₹{mean if mean else 'N/A':>12}<br>
                Window Std:   ₹{std  if std  else 'N/A':>12}<br>
                Z-Score:      <span style="color:{'#EF4444' if flagged else '#10B981'}; font-weight:800;">
                                {f"{z:.4f}" if z is not None else 'N/A (insufficient history)'}
                              </span><br>
                Threshold:    σ = {sim_thresh:.1f}<br>
                Hour Risk:    {'⚠️ Late-night (1–4 AM)' if late_night else '✓ Normal hour'}<br>
                Decision:     {'🚨 FLAGGED' if flagged else '✅ CLEAR'}
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Top-5 Min-Heap risk leaderboard
            top_risks = monitor.top_risks()
            if top_risks:
                st.markdown('<div class="section-header">🏆 Top-5 Risk Leaderboard (Min-Heap)</div>',
                            unsafe_allow_html=True)
                for i, e in enumerate(top_risks[:5], 1):
                    flag_icon = "🚨" if e["flagged"] else "✓"
                    color     = "#EF4444" if e["flagged"] else "#10B981"
                    st.markdown(f"""
                    <div class="risk-row">
                      <span class="risk-rank">#{i}</span>
                      <span class="risk-id">{e['tx_id']}</span>
                      <span class="risk-amt">₹{e['amount']:>10,.0f}</span>
                      <span class="risk-z" style="color:{color}">Z={e['z_score']:.3f} {flag_icon}</span>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="display:flex; flex-direction:column; align-items:center;
                        justify-content:center; height:400px; opacity:0.4;">
              <div style="font-size:4rem;">⚡</div>
              <div style="color:#94A3B8; margin-top:1rem; font-size:1rem;">
                Configure a transaction and click<br>
                <strong>Analyze Transaction</strong> to run the streaming detector
              </div>
            </div>
            """, unsafe_allow_html=True)
