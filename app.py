import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Server Monitor — ML Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .main-header h1 { font-size: 2.2rem; margin: 0; }
    .main-header p  { font-size: 1rem; opacity: 0.8; margin: 0.5rem 0 0; }

    .metric-card {
        background: #f8f9fc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-card h3 { color: #4a5568; font-size: 0.85rem; margin: 0 0 0.4rem; }
    .metric-card .val { font-size: 1.8rem; font-weight: 700; color: #2d3748; }

    .alert-critical {
        background: #fff5f5; border-left: 5px solid #e53e3e;
        padding: 1.2rem; border-radius: 8px; margin: 1rem 0;
    }
    .alert-ok {
        background: #f0fff4; border-left: 5px solid #38a169;
        padding: 1.2rem; border-radius: 8px; margin: 1rem 0;
    }
    .section-title {
        font-size: 1.1rem; font-weight: 700;
        color: #2d3748; margin: 1.5rem 0 0.8rem;
        border-bottom: 2px solid #e2e8f0; padding-bottom: 0.4rem;
    }
    .stSlider > div > div > div { background: #667eea; }
</style>
""", unsafe_allow_html=True)


# ── Load model artifacts ──────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("model_meta.json") as f:
        meta = json.load(f)
    return model, scaler, meta

model, scaler, meta = load_artifacts()
FEATURES      = meta["features"]
RESULTS       = meta["results"]
BEST_NAME     = meta["best_model_name"]
NEEDS_SCALE   = meta["needs_scale"]
FEAT_IMP      = meta.get("feature_importance", {})


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🏦 Bank Server Health Predictor</h1>
  <p>Real-time ML-powered server status prediction &nbsp;·&nbsp; Model: <b>{}</b></p>
</div>
""".format(BEST_NAME), unsafe_allow_html=True)


# ── Sidebar – Model Intelligence ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 Model Intelligence")
    st.info(f"**Deployed Model:** {BEST_NAME}")

    best_r = RESULTS[BEST_NAME]
    st.markdown("### 📊 Performance")
    for label, key in [("ROC-AUC", "roc_auc"), ("F1 Score", "f1"),
                        ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall")]:
        val = best_r[key]
        bar = "█" * int(val * 20) + "░" * (20 - int(val * 20))
        st.markdown(f"**{label}:** `{val:.4f}`")
        st.progress(float(val))

    st.markdown("---")
    st.markdown("### 🏆 All Models Comparison")
    comp_df = pd.DataFrame(RESULTS).T[["accuracy","f1","roc_auc"]].sort_values("roc_auc", ascending=False)
    comp_df.columns = ["Accuracy","F1","ROC-AUC"]
    st.dataframe(comp_df.style.highlight_max(color="#c6f6d5").format("{:.4f}"), use_container_width=True)

    if FEAT_IMP:
        st.markdown("---")
        st.markdown("### 🔍 Feature Importance")
        fi_df = pd.Series(FEAT_IMP).sort_values(ascending=True)
        fig_fi, ax_fi = plt.subplots(figsize=(4, 3.5))
        colors = ["#667eea" if v < 0.1 else "#e53e3e" for v in fi_df.values]
        ax_fi.barh(fi_df.index, fi_df.values, color=colors)
        ax_fi.set_xlabel("Importance", fontsize=8)
        ax_fi.tick_params(labelsize=7)
        ax_fi.set_title("Feature Importances", fontsize=9)
        fig_fi.tight_layout()
        st.pyplot(fig_fi, use_container_width=True)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Single Prediction", "📋 Batch Prediction", "📈 Model Analysis"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – Single Prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">⚙️ Server Metrics Input</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🖥️ Compute Resources**")
        cpu    = st.slider("CPU Usage (%)",           0.0, 100.0, 60.0, 0.1)
        memory = st.slider("Memory Usage (%)",        0.0, 100.0, 65.0, 0.1)
        disk   = st.slider("Disk Usage (%)",          0.0, 100.0, 50.0, 0.1)
        temp   = st.slider("Temperature (°C)",        20.0, 95.0, 48.0, 0.1)

    with col2:
        st.markdown("**🌐 Network & Connections**")
        latency     = st.slider("Network Latency (ms)",   0.0, 500.0, 50.0, 0.1)
        connections = st.number_input("Active Connections", 0, 10000, 200, step=10)
        rps         = st.number_input("Requests per Second", 0, 10000, 500, step=10)

    with col3:
        st.markdown("**⚠️ Health Indicators**")
        error_rate    = st.slider("Error Rate (%)",       0.0, 100.0, 2.0, 0.01)
        response_time = st.slider("Response Time (ms)",   0.0, 5000.0, 200.0, 1.0)

        st.markdown("---")
        predict_btn = st.button("🚀 Predict Server Status", type="primary", use_container_width=True)


    if predict_btn:
        input_data = pd.DataFrame([[
            cpu, memory, disk, latency, connections,
            error_rate, rps, response_time, temp
        ]], columns=FEATURES)

        X_in = scaler.transform(input_data) if NEEDS_SCALE else input_data.values
        pred  = model.predict(X_in)[0]
        proba = model.predict_proba(X_in)[0]

        healthy_prob = proba[0] * 100
        critical_prob= proba[1] * 100

        st.markdown('<div class="section-title">🎯 Prediction Result</div>', unsafe_allow_html=True)

        if pred == 1:
            st.markdown(f"""
            <div class="alert-critical">
                <h2>🔴 CRITICAL SERVER STATUS DETECTED</h2>
                <p style="font-size:1.1rem">The model predicts this server is in a <b>critical / failed state</b>.</p>
                <p><b>Confidence: {critical_prob:.1f}%</b></p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="alert-ok">
                <h2>🟢 SERVER OPERATING NORMALLY</h2>
                <p style="font-size:1.1rem">The model predicts this server is <b>healthy and operational</b>.</p>
                <p><b>Confidence: {healthy_prob:.1f}%</b></p>
            </div>""", unsafe_allow_html=True)

        # Gauge chart
        c1, c2, c3 = st.columns([1, 2, 1])
        with c2:
            fig, ax = plt.subplots(figsize=(5, 3), subplot_kw=dict(aspect="equal"))
            theta = np.linspace(np.pi, 0, 300)
            ax.plot(np.cos(theta), np.sin(theta), lw=20, color="#e2e8f0", solid_capstyle="round")

            risk = critical_prob / 100
            end  = np.pi - risk * np.pi
            theta_fill = np.linspace(np.pi, end, 300)
            color = "#e53e3e" if risk > 0.5 else ("#f6ad55" if risk > 0.3 else "#38a169")
            ax.plot(np.cos(theta_fill), np.sin(theta_fill), lw=20, color=color, solid_capstyle="round")

            ax.text(0, 0.15, f"{critical_prob:.1f}%", ha="center", va="center",
                    fontsize=26, fontweight="bold", color=color)
            ax.text(0, -0.25, "Critical Probability", ha="center", va="center",
                    fontsize=10, color="#718096")
            ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.5, 1.2)
            ax.axis("off")
            fig.patch.set_alpha(0); ax.patch.set_alpha(0)
            st.pyplot(fig, use_container_width=True)

        # Risk breakdown
        st.markdown('<div class="section-title">📊 Probability Breakdown</div>', unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        with b1:
            st.metric("🟢 Healthy Probability",  f"{healthy_prob:.2f}%")
            st.progress(float(healthy_prob / 100))
        with b2:
            st.metric("🔴 Critical Probability", f"{critical_prob:.2f}%")
            st.progress(float(critical_prob / 100))

        # Contributing factors
        if FEAT_IMP:
            st.markdown('<div class="section-title">🔍 Key Contributing Factors</div>', unsafe_allow_html=True)
            values = input_data.iloc[0]
            contrib = {f: FEAT_IMP.get(f, 0) * values[f] for f in FEATURES}
            top3 = sorted(contrib, key=lambda k: abs(contrib[k]), reverse=True)[:3]
            cols = st.columns(3)
            for i, feat in enumerate(top3):
                with cols[i]:
                    st.info(f"**{feat.replace('_',' ')}**\nValue: `{values[feat]:.2f}`\nImportance: `{FEAT_IMP.get(feat,0):.3f}`")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – Batch Prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">📁 Upload CSV for Batch Prediction</div>', unsafe_allow_html=True)
    st.info(f"CSV must contain these columns: `{', '.join(FEATURES)}`")

    uploaded = st.file_uploader("Upload server metrics CSV", type=["csv"])

    if uploaded:
        batch_df = pd.read_csv(uploaded)
        st.write(f"**Loaded {len(batch_df):,} rows**")
        st.dataframe(batch_df.head(), use_container_width=True)

        missing = [c for c in FEATURES if c not in batch_df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            X_batch = batch_df[FEATURES]
            X_sc    = scaler.transform(X_batch) if NEEDS_SCALE else X_batch.values
            preds   = model.predict(X_sc)
            probas  = model.predict_proba(X_sc)[:, 1]

            batch_df["Predicted_Status"] = preds
            batch_df["Critical_Probability_%"] = (probas * 100).round(2)
            batch_df["Status_Label"] = batch_df["Predicted_Status"].map({0: "✅ Healthy", 1: "🔴 Critical"})

            st.markdown('<div class="section-title">📊 Batch Results Summary</div>', unsafe_allow_html=True)
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total Records",   len(batch_df))
            s2.metric("🟢 Healthy",      int((preds == 0).sum()))
            s3.metric("🔴 Critical",     int((preds == 1).sum()))
            s4.metric("Critical Rate",   f"{100*preds.mean():.1f}%")

            st.dataframe(batch_df[["Status_Label","Critical_Probability_%"] + FEATURES], use_container_width=True)

            csv_out = batch_df.to_csv(index=False)
            st.download_button("⬇️ Download Results CSV", csv_out,
                               file_name="server_predictions.csv", mime="text/csv",
                               use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – Model Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">📊 Model Performance Comparison</div>', unsafe_allow_html=True)

    metrics = ["accuracy", "f1", "roc_auc", "precision", "recall"]
    labels  = ["Accuracy", "F1", "ROC-AUC", "Precision", "Recall"]
    model_names = list(RESULTS.keys())
    x = np.arange(len(model_names))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 5))
    palette = ["#667eea","#f6ad55","#68d391","#fc8181","#76e4f7"]
    for i, (m, lbl) in enumerate(zip(metrics, labels)):
        vals = [RESULTS[n][m] for n in model_names]
        bars = ax.bar(x + i*width, vals, width, label=lbl, color=palette[i], alpha=0.85)

    ax.set_xticks(x + width*2)
    ax.set_xticklabels(model_names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("All Models — Multi-Metric Comparison", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.axhline(0.95, color="gray", linestyle="--", alpha=0.4, lw=0.8)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

    # ROC-AUC bar
    st.markdown('<div class="section-title">🏆 ROC-AUC Ranking</div>', unsafe_allow_html=True)
    roc_df = pd.Series({n: RESULTS[n]["roc_auc"] for n in model_names}).sort_values(ascending=False)
    fig2, ax2 = plt.subplots(figsize=(8, 3.5))
    colors2 = ["#e53e3e" if n == BEST_NAME else "#667eea" for n in roc_df.index]
    bars2 = ax2.barh(roc_df.index, roc_df.values, color=colors2, alpha=0.85)
    for bar, val in zip(bars2, roc_df.values):
        ax2.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                 f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel("ROC-AUC Score")
    ax2.set_title("Model Ranking by ROC-AUC  (🔴 = Selected)", fontweight="bold")
    ax2.spines[["top","right"]].set_visible(False)
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)

    st.markdown('<div class="section-title">📋 Full Metrics Table</div>', unsafe_allow_html=True)
    full_df = pd.DataFrame(RESULTS).T.sort_values("roc_auc", ascending=False)
    full_df.columns = ["Accuracy","F1","ROC-AUC","Precision","Recall","CV F1 Mean","CV F1 Std"]
    st.dataframe(
        full_df.style
          .highlight_max(subset=["Accuracy","F1","ROC-AUC","Precision","Recall","CV F1 Mean"], color="#c6f6d5")
          .format("{:.4f}"),
        use_container_width=True
    )

    st.markdown(f"""
    ---
    ### 🏅 Why {BEST_NAME} was selected
    - **Highest ROC-AUC** ({RESULTS[BEST_NAME]['roc_auc']:.4f}) — best discrimination between healthy and critical servers  
    - **Strong F1 Score** ({RESULTS[BEST_NAME]['f1']:.4f}) — balanced precision/recall on imbalanced classes (6.9% critical rate)  
    - **Robust CV Performance** ({RESULTS[BEST_NAME]['cv_f1_mean']:.4f} ± {RESULTS[BEST_NAME]['cv_f1_std']:.4f}) — stable across cross-validation folds  
    """)
