import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── GREEN THEME CSS ────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #f0f7f2;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1b4d2e 0%, #2d7d46 100%);
    }
    [data-testid="stSidebar"] * {
        color: #e8f5ec !important;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stNumberInput label {
        color: #97d7a8 !important;
        font-weight: 600;
    }

    /* Header / title */
    .main-header {
        background: linear-gradient(135deg, #1b4d2e 0%, #2d7d46 60%, #52b76a 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(27,77,46,0.25);
    }
    .main-header h1 {
        color: #ffffff !important;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #97d7a8;
        font-size: 1rem;
        margin: 0.4rem 0 0 0;
    }

    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 14px;
        padding: 1.3rem 1.5rem;
        border-left: 5px solid #2d7d46;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        margin-bottom: 1rem;
    }
    .metric-card h3 {
        color: #1b4d2e;
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin: 0 0 0.3rem 0;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 800;
        color: #2d7d46;
        line-height: 1;
    }

    /* Prediction box */
    .pred-churn {
        background: linear-gradient(135deg, #c0392b, #e74c3c);
        color: white;
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 6px 24px rgba(192,57,43,0.3);
    }
    .pred-no-churn {
        background: linear-gradient(135deg, #1b4d2e, #2d7d46);
        color: white;
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 6px 24px rgba(27,77,46,0.3);
    }
    .pred-box h2 { font-size: 1.8rem; margin: 0.3rem 0; }
    .pred-box p  { opacity: 0.9; margin: 0; }

    /* Section headers */
    .section-title {
        color: #1b4d2e;
        font-size: 1.3rem;
        font-weight: 700;
        padding-bottom: 0.4rem;
        border-bottom: 3px solid #52b76a;
        margin-bottom: 1rem;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #1b4d2e, #2d7d46) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        padding: 0.75rem 2rem !important;
        width: 100% !important;
        box-shadow: 0 4px 14px rgba(27,77,46,0.35) !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        opacity: 0.88 !important;
        transform: translateY(-1px) !important;
    }

    /* Info banner */
    .info-banner {
        background: #e8f5ec;
        border: 1.5px solid #52b76a;
        border-radius: 10px;
        padding: 0.8rem 1.2rem;
        color: #1b4d2e;
        font-size: 0.92rem;
        margin-bottom: 1rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #5a6a5f;
        font-size: 0.8rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #c5dfc9;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─── LOAD MODEL ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

bundle = load_model()
model    = bundle["model"]
le_dict  = bundle["le_dict"]
features = bundle["feature_names"]


# ─── HEADER ─────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🌿 Customer Churn Predictor</h1>
    <p>Random Forest ML Model &nbsp;|&nbsp; B.Tech Gen AI Project &nbsp;|&nbsp; Real-time Prediction</p>
</div>
""", unsafe_allow_html=True)


# ─── SIDEBAR — INPUT FORM ───────────────────────────────────
st.sidebar.markdown("## 🎛️ Customer Details")
st.sidebar.markdown("Fill in the customer information below:")
st.sidebar.markdown("---")

age = st.sidebar.slider("🎂 Age", min_value=27, max_value=38, value=31, step=1)

frequent_flyer = st.sidebar.selectbox(
    "✈️ Frequent Flyer",
    options=["No", "Yes", "No Record"],
    help="Has the customer registered as a frequent flyer?"
)

annual_income = st.sidebar.selectbox(
    "💰 Annual Income Class",
    options=["Low Income", "Middle Income", "High Income"]
)

services_opted = st.sidebar.slider(
    "🛎️ Services Opted", min_value=1, max_value=6, value=2,
    help="Number of additional services the customer opted for (1–6)"
)

account_synced = st.sidebar.selectbox(
    "📱 Account Synced to Social Media",
    options=["No", "Yes"]
)

booked_hotel = st.sidebar.selectbox(
    "🏨 Booked Hotel or Not",
    options=["No", "Yes"]
)

st.sidebar.markdown("---")
predict_btn = st.sidebar.button("🔍 Predict Churn", use_container_width=True)


# ─── ENCODE INPUT ───────────────────────────────────────────
def encode_input():
    ff_enc  = le_dict["FrequentFlyer"].transform([frequent_flyer])[0]
    ai_enc  = le_dict["AnnualIncomeClass"].transform([annual_income])[0]
    as_enc  = le_dict["AccountSyncedToSocialMedia"].transform([account_synced])[0]
    bh_enc  = le_dict["BookedHotelOrNot"].transform([booked_hotel])[0]
    return pd.DataFrame([[age, ff_enc, ai_enc, services_opted, as_enc, bh_enc]],
                        columns=features)


# ─── MAIN LAYOUT ────────────────────────────────────────────
col1, col2 = st.columns([1.1, 1], gap="large")

with col1:
    st.markdown('<div class="section-title">📋 Customer Summary</div>', unsafe_allow_html=True)

    # Display input summary as cards
    summary_data = {
        "Age": (str(age), "years old"),
        "Frequent Flyer": (frequent_flyer, "status"),
        "Annual Income": (annual_income, "category"),
        "Services Opted": (str(services_opted), "services"),
        "Social Media Sync": (account_synced, "linked"),
        "Hotel Booked": (booked_hotel, ""),
    }
    col_a, col_b = st.columns(2)
    for i, (label, (val, sub)) in enumerate(summary_data.items()):
        target_col = col_a if i % 2 == 0 else col_b
        with target_col:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{label}</h3>
                <div class="value">{val}</div>
                <small style="color:#5a6a5f">{sub}</small>
            </div>
            """, unsafe_allow_html=True)

    # Feature importance chart
    st.markdown('<div class="section-title" style="margin-top:1.5rem">📊 Feature Importance</div>',
                unsafe_allow_html=True)
    importances = model.feature_importances_
    feat_labels = ["Age", "Freq. Flyer", "Income Class", "Services", "Social Sync", "Hotel Booked"]
    sorted_idx  = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    colors = ["#1b4d2e" if i == sorted_idx[-1] else "#52b76a" for i in sorted_idx]
    bars = ax.barh(range(len(sorted_idx)), importances[sorted_idx], color=colors, edgecolor='none', height=0.6)
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels([feat_labels[i] for i in sorted_idx], fontsize=10)
    ax.set_xlabel("Importance Score", fontsize=9, color="#5a6a5f")
    ax.set_title("Which features matter most?", fontsize=11, fontweight='bold', color="#1b4d2e", pad=8)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='x', colors='#5a6a5f', labelsize=9)
    ax.tick_params(axis='y', colors='#1b4d2e')
    ax.set_facecolor('#f0f7f2')
    fig.patch.set_facecolor('#f0f7f2')
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height()/2,
                f'{w:.3f}', va='center', fontsize=8, color='#1b4d2e')
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()


with col2:
    st.markdown('<div class="section-title">🎯 Prediction Result</div>', unsafe_allow_html=True)

    if predict_btn:
        input_df   = encode_input()
        prediction = model.predict(input_df)[0]
        proba      = model.predict_proba(input_df)[0]

        churn_prob    = round(proba[1] * 100, 1)
        no_churn_prob = round(proba[0] * 100, 1)

        if prediction == 1:
            st.markdown(f"""
            <div class="pred-churn pred-box">
                <div style="font-size:3rem">⚠️</div>
                <h2>Likely to Churn</h2>
                <p style="font-size:1.5rem; font-weight:800">{churn_prob}% probability</p>
                <p>This customer is at high risk of churning.<br>Consider targeted retention offers.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="pred-no-churn pred-box">
                <div style="font-size:3rem">✅</div>
                <h2>Not Likely to Churn</h2>
                <p style="font-size:1.5rem; font-weight:800">{no_churn_prob}% probability</p>
                <p>This customer appears satisfied.<br>Keep up the good service!</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Probability donut chart
        fig2, ax2 = plt.subplots(figsize=(4.5, 3.5))
        sizes  = [no_churn_prob, churn_prob]
        colors_p = ['#2d7d46', '#e74c3c']
        wedges, texts, autotexts = ax2.pie(
            sizes, labels=['No Churn', 'Churn'],
            colors=colors_p, autopct='%1.1f%%',
            startangle=90, pctdistance=0.75,
            wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2)
        )
        for t in texts:
            t.set_fontsize(10); t.set_color('#1b4d2e'); t.set_fontweight('bold')
        for at in autotexts:
            at.set_fontsize(10); at.set_color('white'); at.set_fontweight('bold')
        ax2.set_title("Churn Probability Breakdown", fontsize=11,
                      fontweight='bold', color='#1b4d2e', pad=10)
        fig2.patch.set_facecolor('#f0f7f2')
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

        # Risk level indicator
        st.markdown("<br>", unsafe_allow_html=True)
        risk_color = "#e74c3c" if churn_prob >= 50 else ("#f39c12" if churn_prob >= 30 else "#2d7d46")
        risk_label = "🔴 High Risk" if churn_prob >= 50 else ("🟡 Medium Risk" if churn_prob >= 30 else "🟢 Low Risk")
        st.markdown(f"""
        <div style="background:white; border-radius:12px; padding:1rem 1.3rem;
                    border-left:5px solid {risk_color}; box-shadow:0 2px 10px rgba(0,0,0,0.07)">
            <strong style="color:{risk_color}; font-size:1.1rem">{risk_label}</strong>
            <div style="background:#e8e8e8; border-radius:999px; height:10px; margin-top:0.6rem; overflow:hidden">
                <div style="background:{risk_color}; width:{churn_prob}%; height:100%; border-radius:999px;
                            transition: width 0.6s ease"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.8rem; color:#5a6a5f; margin-top:0.3rem">
                <span>Low</span><span>Medium</span><span>High</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="info-banner">
            👈 &nbsp; Fill in the customer details in the sidebar and click <strong>Predict Churn</strong> to see results.
        </div>
        """, unsafe_allow_html=True)

        # Show model stats while waiting
        st.markdown('<div class="section-title" style="margin-top:1rem">📈 Model Statistics</div>',
                    unsafe_allow_html=True)
        stats = [
            ("🎯 Accuracy", "87.4%", "On held-out test set"),
            ("🌲 Estimators", "100", "Decision trees in forest"),
            ("📦 Training Samples", "763", "80% of 954 records"),
            ("🧪 Test Samples", "191", "20% held out for eval"),
        ]
        for label, val, sub in stats:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{label}</h3>
                <div class="value">{val}</div>
                <small style="color:#5a6a5f">{sub}</small>
            </div>
            """, unsafe_allow_html=True)

        # Churn distribution chart
        st.markdown('<div class="section-title">📊 Dataset Class Distribution</div>',
                    unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(5, 2.8))
        labels_d = ['No Churn (730)', 'Churn (224)']
        vals_d   = [730, 224]
        bars3 = ax3.bar(labels_d, vals_d, color=['#2d7d46', '#e74c3c'], width=0.45,
                        edgecolor='none', zorder=3)
        ax3.set_ylabel("Count", fontsize=9, color='#5a6a5f')
        ax3.set_title("Churn Distribution in Training Data", fontsize=11,
                      fontweight='bold', color='#1b4d2e', pad=8)
        ax3.spines[['top', 'right', 'left']].set_visible(False)
        ax3.set_facecolor('#f0f7f2')
        fig3.patch.set_facecolor('#f0f7f2')
        ax3.tick_params(colors='#5a6a5f')
        ax3.yaxis.grid(True, color='white', linewidth=1.5, zorder=2)
        for b in bars3:
            ax3.text(b.get_x() + b.get_width()/2, b.get_height() + 8,
                     str(int(b.get_height())), ha='center', fontsize=10,
                     fontweight='bold', color='#1b4d2e')
        plt.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        plt.close()


# ─── FOOTER ─────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    🌿 Customer Churn Predictor &nbsp;|&nbsp; B.Tech Gen AI – 2nd Semester Final Project &nbsp;|&nbsp; Random Forest Classifier
</div>
""", unsafe_allow_html=True)
