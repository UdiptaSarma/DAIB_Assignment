"""
Managerial Fraud Analytics & Risk Explanation Chatbot
IEEE-CIS E-Commerce Fraud Detection — Problem Statement F5: "Which card transactions are fraudulent?"

Built with Streamlit, Scikit-Learn, Plotly, and Google Gemini API (`google-genai` SDK).
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from google import genai
    from google.genai import types
    GENAI_SDK_AVAILABLE = True
except ImportError:
    genai = None  # type: ignore
    types = None  # type: ignore
    GENAI_SDK_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants & Ground-Truth Project Specifications (Problem Statement F5)
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
LR_ARTIFACT_PATH = APP_DIR / "fraud_lr_pipeline.joblib"
KM_ARTIFACT_PATH = APP_DIR / "fraud_kmeans_bundle.joblib"
SAMPLE_CSV_PATH = APP_DIR / "sample_test_transactions.csv"
FALLBACK_MARKER_PATH = APP_DIR / ".using_fallback_artifacts"

NUM_COLS: List[str] = [
    "TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "dist1",
    "C1", "C2", "C13", "D1", "D2", "D3", "D4", "D10", "D15", "day_bin", "hour_bin",
]
CAT_COLS: List[str] = ["ProductCD", "card4", "card6", "P_emaildomain"]
ALL_FEATURES: List[str] = NUM_COLS + CAT_COLS
KM_COLS: List[str] = ["TransactionAmt", "C1", "C2", "C13", "D1", "D15"]

FALLBACK_TRAINING_MEDIANS: Dict[str, float] = {
    "TransactionAmt": 68.95,
    "card1": 9633.0,
    "card2": 361.0,
    "card3": 150.0,
    "card5": 226.0,
    "addr1": 299.0,
    "dist1": 9.0,
    "C1": 1.0,
    "C2": 1.0,
    "C13": 2.0,
    "D1": 1.0,
    "D2": 97.0,
    "D3": 8.0,
    "D4": 22.0,
    "D10": 12.0,
    "D15": 46.0,
    "day_bin": 64.0,
    "hour_bin": 16.0,
}

PRODUCT_CATEGORIES = ["W", "C", "S", "H", "R"]
PRODUCT_LABELS = {
    "W": "W — Standard Web / Retail (~2.0% fraud)",
    "C": "C — High-Risk Digital / Intl (~11.7% fraud)",
    "S": "S — Service / Subscription (~5.9% fraud)",
    "H": "H — Home / Gift / Hospitality (~4.8% fraud)",
    "R": "R — Recurring / Reservation (~3.8% fraud)",
}

CARD4_OPTIONS = ["visa", "mastercard", "discover", "american express"]
CARD6_OPTIONS = ["debit", "credit", "debit or credit", "charge card"]
EMAIL_OPTIONS = [
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "hotmail.fr",
    "anonymous.com",
    "aol.com",
    "outlook.com",
    "icloud.com",
    "msn.com",
    "comcast.net",
    "(Missing / Blank)",
]

PLAIN_FEATURE_NAMES: Dict[str, str] = {
    "TransactionAmt": "Transaction Amount",
    "card1": "Card Account Token (card1)",
    "card2": "Card Bank Group (card2)",
    "card3": "Card Issuer Region (card3)",
    "card5": "Card Tier Code (card5)",
    "addr1": "Billing Region Code (addr1)",
    "dist1": "Billing-to-Purchase Distance (dist1)",
    "C1": "Linked Entity Count (C1, anonymised)",
    "C2": "Velocity Activity Count (C2, anonymised)",
    "C13": "Historical Card Count (C13, anonymised)",
    "D1": "Days Since Card First Seen (D1, anonymised)",
    "D2": "Days Since Last Purchase (D2, anonymised)",
    "D3": "Days Since Recent Txn (D3, anonymised)",
    "D4": "Account Age Signal (D4, anonymised)",
    "D10": "Payment History Age (D10, anonymised)",
    "D15": "Long-Term Account Tenure (D15, anonymised)",
    "day_bin": "Dataset Day Index (day_bin)",
    "hour_bin": "Hour of Day (hour_bin)",
    "ProductCD": "Product Line (ProductCD)",
    "card4": "Card Network (card4)",
    "card6": "Card Funding Type (card6)",
    "P_emaildomain": "Email Domain (P_emaildomain)",
}

# Featured 1-click holdout case presets mapped by TransactionID
FEATURED_PRESETS: List[Tuple[str, int, str]] = [
    ("🔴 True Fraud", 3459432, "High-risk Product C caught at 82.4%"),
    ("🟠 False Alarm", 3459446, "Genuine customer flagged at 91.2%"),
    ("🟡 Missed Fraud", 3459468, "Fraud scoring 39.4% (below 0.50)"),
    ("🟢 Safe Customer", 3459439, "615-day history approved at 21.9%"),
]

KMEANS_CLUSTER_PROFILES: Dict[int, Dict[str, Any]] = {
    0: {
        "short_name": "Mainstream General Volume",
        "name": "Cluster 0 — Mainstream General Volume",
        "transactions": 435772,
        "share_pct": "73.8%",
        "frauds": 18478,
        "weighted_fraud_rate_pct": 0.88,
        "avg_amount": 142.08,
        "badge_color": "#63B3ED",
        "summary": "Largest volume group (73.8% of dataset), moderate basket size ($142.08 avg), baseline weighted fraud rate (0.88%).",
    },
    1: {
        "short_name": "High-Velocity Small-Basket Outlier",
        "name": "Cluster 1 — High-Velocity Small-Basket Outlier",
        "transactions": 906,
        "share_pct": "0.15%",
        "frauds": 109,
        "weighted_fraud_rate_pct": 2.66,
        "avg_amount": 46.35,
        "badge_color": "#F29E86",
        "summary": "Small anomalous cohort (906 txns), elevated C-count activity, smaller basket ($46.35 avg), highest weighted fraud rate (2.66%).",
    },
    2: {
        "short_name": "Established Long-Tenure Segment",
        "name": "Cluster 2 — Established Long-Tenure Segment",
        "transactions": 153862,
        "share_pct": "26.1%",
        "frauds": 2076,
        "weighted_fraud_rate_pct": 0.27,
        "avg_amount": 115.58,
        "badge_color": "#4AD2CF",
        "summary": "Longer account history deltas (D1/D15), $115.58 avg basket, lowest weighted fraud rate (0.27%).",
    },
}

MANAGER_QUICK_PROMPTS: List[Tuple[str, str, str]] = [
    (
        "🔍 Explain This Transaction's Score",
        "Why was it flagged/approved & what should analysts do next?",
        "Explain why this specific transaction was flagged or approved and what our fraud review team should do next.",
    ),
    (
        "⚖️ 7% Precision vs. 77.9% Recall",
        "Plain-business impact on customer friction & review cost",
        "Our precision is only 7% while recall is 77.9%. Explain in plain business terms what this means for customer friction and manual review costs.",
    ),
    (
        "🎚️ Raising Threshold Above 0.50",
        "What business trade-off happens when we cut false alarms?",
        "If we raise the alert threshold above 0.50 to reduce false alarms, what trade-off do we face?",
    ),
    (
        "🛡️ K-Means & Responsible AI Risks",
        "Cluster insights + Bias, Privacy, Hallucination & Explainability",
        "What do the K-Means clusters tell us, and what are the Responsible AI risks (bias, privacy, hallucination, explainability) of deploying this system?",
    ),
]

GEMINI_MODEL_OPTIONS: List[str] = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


# ---------------------------------------------------------------------------
# Page Setup & Cohesive Charcoal-Teal Fintech UI Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IEEE-CIS Fraud Analytics & GenAI Risk Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Lock cohesive dark charcoal-teal fintech palette across all browsers */
    .stApp {
        background-color: #0D1518;
        color: #E6EFF2;
    }
    section[data-testid="stSidebar"] {
        background-color: #121D22;
        border-right: 1px solid #20333B;
    }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.2rem;
        max-width: 1380px;
    }

    /* Top Executive Banner */
    .hero-banner {
        background: linear-gradient(135deg, #132329 0%, #183138 100%);
        border: 1px solid #26454E;
        border-left: 5px solid #2BB3B1;
        border-radius: 12px;
        padding: 1.15rem 1.45rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
    }
    .hero-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.6rem;
    }
    .hero-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #F0F7F9;
        margin: 0;
        letter-spacing: -0.015em;
    }
    .hero-subtitle {
        margin: 0.3rem 0 0 0;
        font-size: 0.88rem;
        color: #9EB8C0;
    }

    /* 3-Step Onboarding Strip */
    .workflow-strip {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.75rem;
        margin-bottom: 1.05rem;
    }
    @media (max-width: 900px) {
        .workflow-strip { grid-template-columns: 1fr; }
    }
    .workflow-step {
        background-color: #131F24;
        border: 1px solid #21353D;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        display: flex;
        align-items: flex-start;
        gap: 0.65rem;
    }
    .step-num {
        background-color: rgba(43, 179, 177, 0.18);
        color: #4AD2CF;
        border: 1px solid rgba(43, 179, 177, 0.45);
        font-weight: 700;
        font-size: 0.78rem;
        min-width: 24px;
        height: 24px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-top: 0.1rem;
    }
    .step-title {
        font-size: 0.82rem;
        font-weight: 600;
        color: #E4F0F3;
        margin-bottom: 0.1rem;
    }
    .step-desc {
        font-size: 0.76rem;
        color: #8EA8B2;
        line-height: 1.35;
    }

    /* Live Decision Cockpit Card */
    .cockpit-card {
        background-color: #142126;
        border: 1px solid #243A42;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        height: 100%;
    }
    .cockpit-flagged {
        border-top: 3px solid #E07A5F;
    }
    .cockpit-approved {
        border-top: 3px solid #2BB3B1;
    }

    /* Custom Risk Meter Bar */
    .meter-wrap {
        margin: 0.85rem 0 0.75rem 0;
    }
    .meter-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.74rem;
        color: #8EA8B2;
        margin-bottom: 0.3rem;
    }
    .meter-track {
        position: relative;
        height: 14px;
        background: linear-gradient(90deg, rgba(43,179,177,0.30) 0%, rgba(233,196,106,0.35) 50%, rgba(224,122,95,0.45) 100%);
        border: 1px solid #2A434C;
        border-radius: 999px;
        overflow: visible;
    }
    .meter-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.25s ease;
    }
    .meter-thresh-line {
        position: absolute;
        top: -5px;
        bottom: -5px;
        width: 3px;
        background-color: #F4F9FA;
        border-radius: 2px;
        box-shadow: 0 0 6px rgba(0,0,0,0.7);
    }

    /* Generic KPI & Info Cards */
    .kpi-card {
        background-color: #142126;
        border: 1px solid #233840;
        border-radius: 11px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8CA6B0;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 700;
        color: #EFF7F9;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #87A2AC;
        margin-top: 0.28rem;
        line-height: 1.35;
    }

    /* Badges */
    .badge-flagged {
        display: inline-block;
        background-color: rgba(224, 122, 95, 0.20);
        color: #F6A58E;
        border: 1px solid rgba(224, 122, 95, 0.60);
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .badge-approved {
        display: inline-block;
        background-color: rgba(43, 179, 177, 0.18);
        color: #53D8D6;
        border: 1px solid rgba(43, 179, 177, 0.55);
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .badge-pill {
        display: inline-block;
        background-color: rgba(43, 179, 177, 0.13);
        color: #70DBD9;
        border: 1px solid #265659;
        padding: 0.18rem 0.6rem;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 500;
    }
    .driver-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.42rem 0.6rem;
        margin-bottom: 0.35rem;
        background-color: #101B1F;
        border: 1px solid #1E3138;
        border-radius: 8px;
        font-size: 0.81rem;
    }
    .driver-pos {
        color: #F4A088;
        font-weight: 700;
        font-family: monospace;
    }
    .driver-neg {
        color: #52D6D4;
        font-weight: 700;
        font-family: monospace;
    }

    /* Confusion Matrix 2x2 Visual Grid */
    .cm-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.7rem;
        margin-top: 0.4rem;
    }
    .cm-cell {
        border-radius: 10px;
        padding: 0.85rem 1rem;
        border: 1px solid #253B43;
        background-color: #132025;
    }
    .cm-tp { border-left: 4px solid #2BB3B1; }
    .cm-tn { border-left: 4px solid #3B82F6; }
    .cm-fp { border-left: 4px solid #E9C46A; }
    .cm-fn { border-left: 4px solid #E07A5F; }

    .caveat-box {
        background-color: rgba(43, 179, 177, 0.09);
        border: 1px solid #264D52;
        border-left: 4px solid #2BB3B1;
        border-radius: 9px;
        padding: 0.78rem 1.05rem;
        font-size: 0.85rem;
        color: #CFE1E6;
        margin: 0.65rem 0;
        line-height: 1.45;
    }
    .rai-card {
        background-color: #142126;
        border: 1px solid #243942;
        border-top: 3px solid #2BB3B1;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Artifact & Data Loaders (with Graceful Dummy Fallback)
# ---------------------------------------------------------------------------
def _ensure_artifacts_exist() -> bool:
    missing_any = not (
        LR_ARTIFACT_PATH.exists() and KM_ARTIFACT_PATH.exists() and SAMPLE_CSV_PATH.exists()
    )
    if missing_any:
        from create_dummy_artifacts import create_dummy_artifacts

        create_dummy_artifacts(APP_DIR)
        FALLBACK_MARKER_PATH.write_text(
            "Fallback synthetic artifacts generated automatically because .joblib files were absent.\n",
            encoding="utf-8",
        )
        return True
    return FALLBACK_MARKER_PATH.exists()


@st.cache_resource(show_spinner="Loading Fraud Detection ML Pipelines...")
def load_ml_artifacts() -> Tuple[Any, Dict[str, Any], Dict[str, float], bool]:
    is_fallback = _ensure_artifacts_exist()
    lr_pipeline = joblib.load(LR_ARTIFACT_PATH)
    km_bundle = joblib.load(KM_ARTIFACT_PATH)

    medians = dict(FALLBACK_TRAINING_MEDIANS)
    try:
        prep = lr_pipeline.named_steps["prep"]
        num_imputer = prep.named_transformers_["num"].named_steps["imputer"]
        fitted_num_cols = list(prep.transformers_[0][2])
        for col, val in zip(fitted_num_cols, num_imputer.statistics_):
            medians[col] = round(float(val), 4)
    except Exception:
        pass

    return lr_pipeline, km_bundle, medians, is_fallback


@st.cache_data(show_spinner=False)
def load_sample_transactions(is_fallback_flag: bool) -> pd.DataFrame:
    _ = is_fallback_flag
    return pd.read_csv(SAMPLE_CSV_PATH)


# ---------------------------------------------------------------------------
# Formatting, Inference & Linear Feature Attribution Engine
# ---------------------------------------------------------------------------
def format_hour_friendly(hour_val: int) -> str:
    h = int(hour_val) % 24
    period = "AM" if h < 12 else "PM"
    h12 = 12 if h % 12 == 0 else h % 12
    window = "Late Night" if h in {0, 1, 2, 3, 4, 5, 23} else ("Morning" if h < 12 else ("Afternoon" if h < 18 else "Evening"))
    return f"{h12}:00 {period} ({window}, hour={h})"


def _humanize_feature_name(feat_out_name: str, row_series: pd.Series, medians: Dict[str, float]) -> str:
    """Convert internal ColumnTransformer names into clear, manager-friendly labels."""
    if feat_out_name.startswith("num__"):
        col = feat_out_name.replace("num__", "", 1)
        friendly = PLAIN_FEATURE_NAMES.get(col, col)
        raw_val = row_series.get(col, np.nan)
        if pd.isna(raw_val):
            return f"{friendly}: Missing (median {medians.get(col, 0):.0f})"
        if col == "TransactionAmt":
            return f"Amount: ${float(raw_val):,.2f}"
        if col == "hour_bin":
            return f"Time: {format_hour_friendly(int(float(raw_val)))}"
        if col in {"day_bin", "card1", "card2", "card3", "card5", "addr1"}:
            return f"{friendly}: {int(float(raw_val))}"
        return f"{friendly}: {float(raw_val):.1f}"

    if feat_out_name.startswith("cat__"):
        rest = feat_out_name.replace("cat__", "", 1)
        for cat_col in CAT_COLS:
            prefix = f"{cat_col}_"
            if rest.startswith(prefix):
                cat_val = rest[len(prefix):]
                friendly = PLAIN_FEATURE_NAMES.get(cat_col, cat_col)
                return f"{friendly} = {cat_val}"
        return rest
    return feat_out_name


def score_single_transaction(
    lr_pipeline: Any,
    km_bundle: Dict[str, Any],
    tx_df: pd.DataFrame,
    threshold: float,
    medians: Dict[str, float],
) -> Dict[str, Any]:
    """Run Logistic Regression probability, exact log-odds attribution, and K-Means clustering."""
    X_row = tx_df[ALL_FEATURES]
    prob = float(lr_pipeline.predict_proba(X_row)[0, 1])
    flagged = prob >= threshold

    prep = lr_pipeline.named_steps["prep"]
    clf = lr_pipeline.named_steps["lr"]
    x_trans = prep.transform(X_row)
    x_vec = x_trans.toarray().ravel() if hasattr(x_trans, "toarray") else np.asarray(x_trans).ravel()

    coefs = clf.coef_.ravel()
    intercept = float(clf.intercept_[0])
    contributions = x_vec * coefs
    total_log_odds = float(intercept + contributions.sum())
    feature_names = prep.get_feature_names_out()

    top_indices = np.argsort(np.abs(contributions))[::-1][:5]
    row_series = X_row.iloc[0]
    top_drivers: List[Dict[str, Any]] = []
    for idx in top_indices:
        c_val = float(contributions[idx])
        raw_name = str(feature_names[idx])
        top_drivers.append(
            {
                "raw_feature": raw_name,
                "feature_label": _humanize_feature_name(raw_name, row_series, medians),
                "scaled_or_encoded_value": round(float(x_vec[idx]), 4),
                "coefficient": round(float(coefs[idx]), 4),
                "log_odds_contribution": round(c_val, 4),
                "direction": "Pushes Risk Up (+)" if c_val >= 0 else "Pulls Risk Down (-)",
            }
        )

    km_cols = km_bundle.get("cols", KM_COLS)
    x_km = km_bundle["scaler"].transform(km_bundle["imputer"].transform(tx_df[km_cols]))
    cluster_id = int(km_bundle["kmeans"].predict(x_km)[0])
    cluster_profile = KMEANS_CLUSTER_PROFILES.get(cluster_id, KMEANS_CLUSTER_PROFILES[0])

    if flagged:
        if prob >= 0.80:
            action_rec = "High-priority review: trigger step-up verification (3DS / OTP) and queue for fraud analyst check. Do NOT auto-reject without verification."
        else:
            action_rec = "Moderate alert above threshold: apply low-friction step-up authentication (OTP / email confirmation) before settlement."
    else:
        action_rec = "Below alert threshold: approve transaction frictionlessly and log under standard post-authorisation monitoring."

    return {
        "probability": prob,
        "probability_pct": round(prob * 100.0, 2),
        "threshold": threshold,
        "is_flagged": flagged,
        "decision_label": "FLAGGED FOR REVIEW" if flagged else "APPROVED",
        "action_recommendation": action_rec,
        "intercept": round(intercept, 4),
        "total_log_odds": round(total_log_odds, 4),
        "cluster_id": cluster_id,
        "cluster_profile": cluster_profile,
        "top_drivers": top_drivers,
    }


# ---------------------------------------------------------------------------
# Grounded System Prompt & Gemini API Integration (`google-genai` SDK)
# ---------------------------------------------------------------------------
def build_grounded_system_prompt(
    score_res: Dict[str, Any],
    tx_df: pd.DataFrame,
    tx_source_desc: str,
    actual_label: Optional[int],
    is_fallback: bool,
) -> str:
    row = tx_df.iloc[0].to_dict()
    clean_inputs = {k: ("MISSING (imputed)" if pd.isna(v) else v) for k, v in row.items()}
    drivers_lines = "\n".join(
        f"  {i+1}. {d['feature_label']} -> log-odds impact: {d['log_odds_contribution']:+.4f} "
        f"(coef={d['coefficient']:+.4f}, transformed_val={d['scaled_or_encoded_value']:+.3f}) [{d['direction']}]"
        for i, d in enumerate(score_res["top_drivers"])
    )
    actual_str = (
        "Not applicable (manual custom simulation)"
        if actual_label is None
        else f"{actual_label} ({'Actual Fraud' if actual_label == 1 else 'Actual Genuine'})"
    )
    c_prof = score_res["cluster_profile"]
    artifact_note = (
        "NOTE: Running on synthetic fallback artifacts because real .joblib files were absent."
        if is_fallback
        else "Active on real trained IEEE-CIS notebook artifacts."
    )

    return f"""You are an executive Managerial Fraud Analytics & Risk Explanation Assistant for our completed IEEE-CIS E-commerce Fraud Detection project (Problem Statement F5: "Which card transactions are fraudulent?").
Speak in clear, structured, executive-ready business language (using short headings or bullet points) tailored to risk managers, payment operations leads, and academic evaluators.

=== 1. STRICT GROUND-TRUTH PROJECT METRICS (NEVER HALLUCINATE OUTSIDE THESE) ===
- Dataset: IEEE-CIS Fraud Detection (`train_transaction.csv` left-joined with `train_identity.csv` on `TransactionID`).
  - Total transactions = 590,540 (569,877 genuine; 20,663 fraudulent = 3.50% fraud prevalence; 144,233 rows have identity info).
- Validation Split: Chronological 80/20 split on `TransactionDT` (Train = 472,432 rows; Holdout Test = 118,108 rows) to prevent temporal data leakage.
- Supervised Classifier (`fraud_lr_pipeline.joblib`):
  - Scikit-learn Pipeline: `ColumnTransformer` + `LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')`.
  - 18 Numeric features (median-imputed + StandardScaler): {NUM_COLS} (where `day_bin = TransactionDT // 86400`, `hour_bin = (TransactionDT % 86400) // 3600`).
  - 4 Categorical features (most-frequent-imputed + OneHotEncoder(handle_unknown='ignore')): {CAT_COLS}.
- Holdout Test Performance (at default 0.50 decision threshold on 118,108 test rows):
  - Precision: 0.070 (7.0% — ~7 out of 100 flagged alerts are true fraud; ~93 out of 100 are false alarms / genuine customers)
  - Recall: 0.779 (77.9% — catches ~78 out of 100 actual frauds; misses ~22 out of 100)
  - F1-Score: 0.128
  - ROC-AUC: 0.779
  - PR-AUC: 0.135
  - Confusion Matrix: TN = 71,987 | FP = 42,057 | FN = 900 | TP = 3,164 (Total actual frauds in test = 4,064; Total alerts flagged = 45,221).
- EDA Key Insights:
  - Fraud rate by ProductCD: `C` (~11.7%, highest), `S` (~5.9%), `H` (~4.8%), `R` (~3.8%), `W` (~2.0%, lowest).
- Unsupervised Exploratory Model (`fraud_kmeans_bundle.joblib`):
  - `KMeans(n_clusters=3)` on {KM_COLS}.
  - Cluster 0: 435,772 txns | 18,478 frauds | weighted fraud rate 0.88% | avg amount $142.08
  - Cluster 1: 906 txns | 109 frauds | weighted fraud rate 2.66% (highest risk profile, smaller basket) | avg amount $46.35
  - Cluster 2: 153,862 txns | 2,076 frauds | weighted fraud rate 0.27% (lowest risk profile) | avg amount $115.58
  - CRUCIAL CAVEAT: K-Means is strictly exploratory behavioral grouping and does NOT classify or predict fraud labels.
- Core Managerial Business Recommendations:
  1. Use Logistic Regression probabilities as a risk-review signal alongside existing rules, NEVER as an automatic customer rejection trigger.
  2. Tune the decision threshold dynamically based on manual review capacity, customer friction / false-decline cost, and chargeback cost.
  3. Continuously monitor precision, recall, and concept drift, retraining regularly as fraudster tactics evolve.

=== 2. LIVE ACTIVE TRANSACTION STATE FROM SIDEBAR ({artifact_note}) ===
- Source: {tx_source_desc}
- Holdout Ground-Truth Label (if known): {actual_str}
- Predicted Fraud Probability: {score_res['probability_pct']:.2f}% (p = {score_res['probability']:.4f}, total log-odds = {score_res['total_log_odds']:+.4f}, intercept = {score_res['intercept']:+.4f})
- Manager's Current Alert Threshold: {score_res['threshold']:.2f} ({score_res['threshold']*100:.0f}%)
- Live Threshold Status: {score_res['decision_label']} (Note: Flagged means routed for proportionate fraud review / step-up verification, NOT auto-declined).
- Exploratory K-Means Assignment: Cluster {score_res['cluster_id']} ({c_prof['name']} — {c_prof['transactions']:,} txns, {c_prof['weighted_fraud_rate_pct']:.2f}% weighted fraud rate, ${c_prof['avg_amount']:.2f} avg amount).
- Top 5 Logistic Regression Feature Contributions Driving This Score:
{drivers_lines}
- Raw Transaction Feature Values: {clean_inputs}

=== 3. MANDATORY RESPONSIBLE AI GUARDRAILS ===
1. Anti-Hallucination: NEVER invent dataset statistics, accuracy figures, dollar losses, or feature importances outside the numbers provided above. If a figure is unavailable (e.g., exact bank chargeback contract fee), state clearly that it must be supplied by finance/operations.
2. Bias & False-Positive Customer Friction: Always remind managers that `class_weight='balanced'` boosts recall (77.9%) at the expense of precision (7.0% at 0.50 threshold — 93% of alerts are genuine customers). Automatic declines would cause severe customer friction and potential disparate impact across regions (`card3`, `addr1`), email providers, or product lines (`ProductCD`).
3. Privacy & PII Protection: Never ask users to paste raw card numbers (PANs), CVVs, full customer names, street addresses, or personal emails. All card/address identifiers in IEEE-CIS are tokenised or domain-level only.
4. Explainability & Feature Opacity: Cite the exact linear log-odds contributions above when explaining a score, and explicitly disclose that `C1..C13` (counting features) and `D1..D15` (time-delta features) are proprietary anonymised Vesta/IEEE-CIS variables whose exact real-world definitions are masked.
"""


def resolve_gemini_api_key(sidebar_key_override: str) -> Tuple[Optional[str], str]:
    if sidebar_key_override and sidebar_key_override.strip():
        return sidebar_key_override.strip(), "Sidebar Input"

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key and str(secret_key).strip() and str(secret_key).strip() != "your-google-gemini-api-key-here":
            return str(secret_key).strip(), "Streamlit Secrets"
    except Exception:
        pass

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key, "Environment Variable"

    return None, "Not Configured"


def generate_gemini_reply(
    api_key: str,
    selected_model: str,
    system_prompt: str,
    chat_history: List[Dict[str, str]],
) -> Tuple[str, str]:
    if not GENAI_SDK_AVAILABLE:
        raise RuntimeError("The `google-genai` package is not installed. Run `pip install google-genai`.")

    client = genai.Client(api_key=api_key)

    contents: List[Any] = []
    for msg in chat_history:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.2,
    )

    fallback_chain = [selected_model]
    if selected_model == "gemini-3.8-flash":
        fallback_chain.append("gemini-2.5-flash")
    elif selected_model == "gemini-3.5-flash-lite":
        fallback_chain.append("gemini-2.5-flash-lite")

    last_err: Optional[Exception] = None
    for candidate_model in fallback_chain:
        try:
            response = client.models.generate_content(
                model=candidate_model,
                contents=contents,
                config=config,
            )
            reply_text = getattr(response, "text", None) or "No text returned by Gemini."
            return reply_text, candidate_model
        except Exception as exc:
            last_err = exc
            err_msg = str(exc).lower()
            if "not_found" in err_msg or "404" in err_msg or "not found" in err_msg:
                continue
            raise

    raise RuntimeError(f"Gemini API call failed: {last_err}")


def format_chat_transcript_markdown(
    chat_history: List[Dict[str, str]],
    score_res: Dict[str, Any],
    tx_source_desc: str,
    selected_model: str,
) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    drivers_md = "\n".join(
        f"  - `{d['feature_label']}`: **{d['log_odds_contribution']:+.4f}** log-odds ({d['direction']})"
        for d in score_res["top_drivers"]
    )
    lines = [
        "# Managerial Fraud Analytics & GenAI Risk Explanation Transcript",
        "",
        "- **Project**: IEEE-CIS E-Commerce Fraud Detection (Problem Statement F5)",
        f"- **Exported At**: {now_str}",
        f"- **Gemini Model Configured**: `{selected_model}`",
        f"- **Active Sidebar Transaction**: {tx_source_desc}",
        f"- **Predicted Fraud Probability**: **{score_res['probability_pct']:.2f}%** (Threshold: `{score_res['threshold']:.2f}` -> **{score_res['decision_label']}**)",
        f"- **Exploratory K-Means Segment**: Cluster {score_res['cluster_id']} ({score_res['cluster_profile']['name']})",
        "- **Top 5 Logistic Regression Log-Odds Drivers**:",
        drivers_md,
        "",
        "---",
        "",
    ]

    if not chat_history:
        lines.append("_No chat interactions recorded yet._")
        return "\n".join(lines)

    turn_num = 0
    for msg in chat_history:
        if msg["role"] == "user":
            turn_num += 1
            lines.append(f"## Interaction {turn_num}")
            lines.append("")
            lines.append(f"**Manager Prompt:**\n> {msg['content']}")
            lines.append("")
        else:
            model_badge = f" _(Model: `{msg.get('model_used', selected_model)}`)_" if msg.get("model_used") else ""
            lines.append(f"**GenAI Risk Assistant Output{model_badge}:**\n\n{msg['content']}")
            lines.append("")
            lines.append("---")
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Load Cached Models & Initialize Session State
# ---------------------------------------------------------------------------
lr_pipeline, km_bundle, training_medians, is_fallback_active = load_ml_artifacts()
sample_df = load_sample_transactions(is_fallback_active)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "selected_sample_idx" not in st.session_state:
    st.session_state.selected_sample_idx = 0

id_to_row_idx: Dict[int, int] = {
    int(row["TransactionID"]): int(i) for i, row in sample_df.iterrows()
}


# ---------------------------------------------------------------------------
# Sidebar — Intuitive Step-by-Step Control Panel
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ Fraud Risk Controls")
    if is_fallback_active:
        st.warning(
            "**Fallback Dummy Artifacts Active:** Real `.joblib` models were not found, so "
            "`create_dummy_artifacts.py` generated synthetic pipelines.",
            icon="⚠️",
        )
    else:
        st.markdown(
            '<span class="badge-pill">✓ Real IEEE-CIS Trained Models Active</span>',
            unsafe_allow_html=True,
        )

    st.markdown("### 1️⃣ Choose Transaction Scenario")
    input_mode = st.radio(
        "Scenario Mode",
        options=["Sample Holdout Transaction", "Build Custom 'What-If' Case"],
        index=0,
        label_visibility="collapsed",
    )

    actual_holdout_label: Optional[int] = None
    tx_source_description: str = ""

    if input_mode == "Sample Holdout Transaction":
        st.caption("Quick-load a representative holdout archetype:")
        p_cols = st.columns(2)
        for p_i, (p_label, p_tid, p_tip) in enumerate(FEATURED_PRESETS):
            if p_tid in id_to_row_idx:
                with p_cols[p_i % 2]:
                    if st.button(p_label, key=f"preset_{p_tid}", help=p_tip, use_container_width=True):
                        st.session_state.selected_sample_idx = id_to_row_idx[p_tid]

        option_labels: List[str] = []
        for idx, r in sample_df.iterrows():
            tid = int(r["TransactionID"])
            icon = "🔴 Fraud" if int(r["isFraud"]) == 1 else "🟢 Genuine"
            amt_s = f"${float(r['TransactionAmt']):,.2f}"
            pcd = str(r["ProductCD"])
            c4 = str(r["card4"]).title()
            option_labels.append(f"{icon} | #{tid} • {amt_s} (Prod {pcd}, {c4})")

        selected_idx = st.selectbox(
            "Or browse all 25 holdout test records:",
            options=list(range(len(sample_df))),
            format_func=lambda i: option_labels[i],
            key="selected_sample_idx",
        )
        selected_row = sample_df.iloc[selected_idx]
        actual_holdout_label = int(selected_row["isFraud"])
        tid_val = int(selected_row["TransactionID"])

        allow_override = st.toggle(
            "✏️ Tweak fields ('What-If' simulation)",
            value=False,
            help="Turn on to modify amount, product, card type, or time of day on this holdout record.",
        )

        if not allow_override:
            active_tx_df = sample_df.iloc[[selected_idx]][ALL_FEATURES].copy()
            tx_source_description = f"Holdout Txn #{tid_val}"
        else:
            base_dict = selected_row[ALL_FEATURES].to_dict()
            c_amt, c_prod = st.columns([1.2, 1.0])
            with c_amt:
                base_dict["TransactionAmt"] = st.number_input(
                    "Amount ($ USD)",
                    min_value=0.01,
                    max_value=50000.0,
                    value=float(base_dict["TransactionAmt"]),
                    step=5.0,
                )
            with c_prod:
                cur_p = str(base_dict["ProductCD"]) if pd.notna(base_dict["ProductCD"]) else "W"
                base_dict["ProductCD"] = st.selectbox(
                    "Product Line",
                    options=PRODUCT_CATEGORIES,
                    index=PRODUCT_CATEGORIES.index(cur_p) if cur_p in PRODUCT_CATEGORIES else 0,
                )
            c_net, c_typ = st.columns(2)
            with c_net:
                cur_c4 = str(base_dict["card4"]) if pd.notna(base_dict["card4"]) else "visa"
                base_dict["card4"] = st.selectbox(
                    "Network",
                    options=CARD4_OPTIONS,
                    index=CARD4_OPTIONS.index(cur_c4) if cur_c4 in CARD4_OPTIONS else 0,
                )
            with c_typ:
                cur_c6 = str(base_dict["card6"]) if pd.notna(base_dict["card6"]) else "debit"
                base_dict["card6"] = st.selectbox(
                    "Card Type",
                    options=CARD6_OPTIONS,
                    index=CARD6_OPTIONS.index(cur_c6) if cur_c6 in CARD6_OPTIONS else 0,
                )
            base_dict["hour_bin"] = st.slider(
                "Hour of Day (0 = Midnight, 14 = 2 PM)",
                min_value=0,
                max_value=23,
                value=int(float(base_dict["hour_bin"])),
            )
            active_tx_df = pd.DataFrame([base_dict])[ALL_FEATURES]
            actual_holdout_label = None
            tx_source_description = f"What-If Edit of Txn #{tid_val}"

    else:
        st.caption("Adjust key checkout details (anonymised technical signals use training medians unless expanded):")
        m_amt = st.number_input(
            "Transaction Amount ($ USD)",
            min_value=0.01,
            max_value=50000.0,
            value=float(training_medians["TransactionAmt"]),
            step=10.0,
        )
        m_prod = st.selectbox(
            "Product Line Category (ProductCD)",
            options=PRODUCT_CATEGORIES,
            index=1,
            format_func=lambda k: PRODUCT_LABELS.get(k, k),
        )
        c_net, c_typ = st.columns(2)
        with c_net:
            m_card4 = st.selectbox("Card Network", options=CARD4_OPTIONS, index=0)
        with c_typ:
            m_card6 = st.selectbox("Funding Type", options=CARD6_OPTIONS, index=1)

        m_email_sel = st.selectbox("Customer Email Domain", options=EMAIL_OPTIONS, index=0)
        m_email = np.nan if m_email_sel == "(Missing / Blank)" else m_email_sel

        c_hr, c_day = st.columns([1.4, 1.0])
        with c_hr:
            m_hour = st.slider("Hour of Day (0–23h)", 0, 23, int(training_medians["hour_bin"]))
        with c_day:
            m_day = st.number_input("Day Index", min_value=0, max_value=365, value=int(training_medians["day_bin"]))

        with st.expander("⚙️ Advanced Technical Signals (Card / C* / D*)"):
            st.caption("Pre-filled with exact IEEE-CIS training medians.")
            a1, a2 = st.columns(2)
            with a1:
                m_card1 = st.number_input("card1 (ID)", 100.0, 25000.0, float(training_medians["card1"]), step=10.0)
                m_card2 = st.number_input("card2 (Bank)", 100.0, 700.0, float(training_medians["card2"]), step=1.0)
                m_card3 = st.number_input("card3 (150=US, 185=Intl)", 100.0, 250.0, float(training_medians["card3"]), step=1.0)
                m_card5 = st.number_input("card5", 100.0, 300.0, float(training_medians["card5"]), step=1.0)
                m_addr1 = st.number_input("addr1 (Region)", 100.0, 600.0, float(training_medians["addr1"]), step=1.0)
                m_dist1 = st.number_input("dist1 (Distance)", 0.0, 10000.0, float(training_medians["dist1"]), step=5.0)
                m_c1 = st.number_input("C1 (Entity Cnt)", 0.0, 5000.0, float(training_medians["C1"]), step=1.0)
                m_c2 = st.number_input("C2 (Velocity Cnt)", 0.0, 5000.0, float(training_medians["C2"]), step=1.0)
            with a2:
                m_c13 = st.number_input("C13 (Card Cnt)", 0.0, 5000.0, float(training_medians["C13"]), step=1.0)
                m_d1 = st.number_input("D1 (Card Age d)", 0.0, 1000.0, float(training_medians["D1"]), step=1.0)
                m_d2 = st.number_input("D2 (Delta d)", 0.0, 1000.0, float(training_medians["D2"]), step=1.0)
                m_d3 = st.number_input("D3 (Gap d)", 0.0, 1000.0, float(training_medians["D3"]), step=1.0)
                m_d4 = st.number_input("D4 (Acct Age d)", 0.0, 1000.0, float(training_medians["D4"]), step=1.0)
                m_d10 = st.number_input("D10 (Pay Age d)", 0.0, 1000.0, float(training_medians["D10"]), step=1.0)
                m_d15 = st.number_input("D15 (Tenure d)", 0.0, 1000.0, float(training_medians["D15"]), step=1.0)

        manual_record = {
            "TransactionAmt": m_amt, "card1": m_card1, "card2": m_card2, "card3": m_card3,
            "card5": m_card5, "addr1": m_addr1, "dist1": m_dist1, "C1": m_c1, "C2": m_c2,
            "C13": m_c13, "D1": m_d1, "D2": m_d2, "D3": m_d3, "D4": m_d4, "D10": m_d10,
            "D15": m_d15, "day_bin": m_day, "hour_bin": m_hour, "ProductCD": m_prod,
            "card4": m_card4, "card6": m_card6, "P_emaildomain": m_email,
        }
        active_tx_df = pd.DataFrame([manual_record])[ALL_FEATURES]
        tx_source_description = f"Custom Case (${m_amt:,.2f}, Prod {m_prod})"

    st.divider()
    st.markdown("### 2️⃣ Tune Alert Threshold")
    decision_threshold = st.slider(
        "Review Cutoff Probability",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="Lower threshold = catch more fraud (higher recall) but more false alarms. Higher threshold = fewer false alarms but more missed fraud.",
    )
    st.caption("Lower (`0.25`) = Aggressive Catch • Default (`0.50`) • Higher (`0.75`) = Fewer False Alarms")

    # Score active transaction
    live_score = score_single_transaction(
        lr_pipeline=lr_pipeline,
        km_bundle=km_bundle,
        tx_df=active_tx_df,
        threshold=decision_threshold,
        medians=training_medians,
    )

    # Compact Sidebar Summary
    m_col1, m_col2 = st.columns(2)
    m_col1.metric(
        "Fraud Risk Score",
        f"{live_score['probability_pct']:.1f}%",
        delta=f"{live_score['probability'] - decision_threshold:+.1%} vs cutoff",
        delta_color="inverse",
    )
    m_col2.metric(
        "Exploratory Segment",
        f"Cluster {live_score['cluster_id']}",
        delta=f"{live_score['cluster_profile']['weighted_fraud_rate_pct']:.2f}% w. fraud",
        delta_color="off",
    )

    st.divider()
    st.markdown("### 3️⃣ Gemini AI Assistant Settings")
    selected_gemini_model = st.selectbox(
        "Gemini Model",
        options=GEMINI_MODEL_OPTIONS,
        index=0,
        help="Default: gemini-3.8-flash. Switch to gemini-3.5-flash-lite if rate-limited.",
    )
    sidebar_api_key = st.text_input(
        "Gemini API Key (optional override)",
        type="password",
        placeholder="Paste AIza... key if needed",
        help="Automatically uses Streamlit Secrets or GEMINI_API_KEY env var when left blank.",
    )
    active_api_key, api_key_source = resolve_gemini_api_key(sidebar_api_key)
    if active_api_key:
        st.caption(f"🟢 Connected via **{api_key_source}**")
    else:
        st.caption("🟡 No API key found — paste key above to enable live AI chat.")


# ---------------------------------------------------------------------------
# Top Executive Hero Header & 3-Step Intuitive Workflow Bar
# ---------------------------------------------------------------------------
active_row = active_tx_df.iloc[0]
email_disp = "Missing" if pd.isna(active_row["P_emaildomain"]) else str(active_row["P_emaildomain"])

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-top">
            <div>
                <h1 class="hero-title">🛡️ Managerial Fraud Analytics &amp; GenAI Risk Advisor</h1>
                <p class="hero-subtitle">
                    IEEE-CIS E-Commerce Card Fraud Detection (Problem Statement F5) &bull;
                    Balanced Logistic Regression + Exploratory K-Means + Grounded Gemini AI
                </p>
            </div>
            <div>
                <span class="badge-pill">Active: {tx_source_description} &bull; ${float(active_row['TransactionAmt']):,.2f} &bull; Prod {active_row['ProductCD']}</span>
            </div>
        </div>
    </div>

    <div class="workflow-strip">
        <div class="workflow-step">
            <span class="step-num">1</span>
            <div>
                <div class="step-title">Select or Tweak a Transaction</div>
                <div class="step-desc">Use the left sidebar's 1-click presets (Fraud, False Alarm, Missed Fraud, Safe) or build a custom case.</div>
            </div>
        </div>
        <div class="workflow-step">
            <span class="step-num">2</span>
            <div>
                <div class="step-title">Inspect Risk Meter &amp; Top 5 Drivers</div>
                <div class="step-desc">Drag the threshold slider to test review policy trade-offs and see exact linear log-odds drivers below.</div>
            </div>
        </div>
        <div class="workflow-step">
            <span class="step-num">3</span>
            <div>
                <div class="step-title">Consult the Grounded GenAI Advisor</div>
                <div class="step-desc">Click a 1-click Manager Question for instant plain-business explanations and export to Markdown.</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if is_fallback_active:
    st.warning(
        "⚠️ **Fallback Mode Active:** Running on synthetic dummy artifacts from `create_dummy_artifacts.py`. "
        "Place real `fraud_lr_pipeline.joblib` and `fraud_kmeans_bundle.joblib` in the app root for real holdout scoring."
    )


# ---------------------------------------------------------------------------
# Always-Visible Live Transaction Risk Cockpit (Intuitive Visual Summary)
# ---------------------------------------------------------------------------
cockpit_left, cockpit_right = st.columns([1.25, 1.35])

with cockpit_left:
    cockpit_cls = "cockpit-flagged" if live_score["is_flagged"] else "cockpit-approved"
    badge_html = (
        '<span class="badge-flagged">⚠️ FLAGGED FOR FRAUD REVIEW</span>'
        if live_score["is_flagged"]
        else '<span class="badge-approved">✓ APPROVED (FRICTIONLESS)</span>'
    )
    score_color = "#F4A088" if live_score["is_flagged"] else "#53D8D6"
    fill_bg = "linear-gradient(90deg, #2BB3B1, #E07A5F)" if live_score["is_flagged"] else "#2BB3B1"
    prob_clamped = max(1.0, min(100.0, live_score["probability_pct"]))
    thresh_pct = round(decision_threshold * 100.0, 1)

    holdout_pill_html = ""
    if actual_holdout_label is not None:
        outcome_lookup = {
            (1, True): ("🎯 True Positive — Actual Fraud Caught", "rgba(43,179,177,0.16)", "#67DFDD"),
            (1, False): ("🚨 False Negative — Actual Fraud Missed at This Threshold", "rgba(224,122,95,0.20)", "#F6A58E"),
            (0, True): ("⚠️ False Positive — Genuine Customer Flagged (Customer Friction!)", "rgba(233,196,106,0.18)", "#F3D382"),
            (0, False): ("✅ True Negative — Genuine Customer Approved Cleanly", "rgba(59,130,246,0.18)", "#93C5FD"),
        }
        o_text, o_bg, o_col = outcome_lookup[(actual_holdout_label, live_score["is_flagged"])]
        holdout_pill_html = (
            f'<div style="margin-top:0.55rem; padding:0.38rem 0.7rem; border-radius:7px; '
            f'background:{o_bg}; color:{o_col}; font-size:0.8rem; font-weight:600;">'
            f'Holdout Ground Truth: {o_text}</div>'
        )

    c_prof = live_score["cluster_profile"]
    st.markdown(
        f"""
        <div class="cockpit-card {cockpit_cls}">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <div class="kpi-label" style="margin-bottom:0.15rem;">Live Transaction Decision</div>
                    <div style="font-size:1.85rem; font-weight:800; color:{score_color}; line-height:1.1;">
                        {live_score['probability_pct']:.1f}% <span style="font-size:0.9rem; font-weight:500; color:#9AB3BC;">Fraud Probability</span>
                    </div>
                </div>
                <div>{badge_html}</div>
            </div>

            <div class="meter-wrap">
                <div class="meter-labels">
                    <span>0% (Low Risk)</span>
                    <span style="color:#F0F7F9; font-weight:600;">Cutoff Threshold: {thresh_pct:.0f}%</span>
                    <span>100% (High Risk)</span>
                </div>
                <div class="meter-track">
                    <div class="meter-fill" style="width:{prob_clamped:.1f}%; background:{fill_bg};"></div>
                    <div class="meter-thresh-line" style="left:{thresh_pct:.1f}%;" title="Alert Cutoff ({thresh_pct:.0f}%)"></div>
                </div>
            </div>

            <div style="font-size:0.83rem; color:#D5E5EA; margin-top:0.65rem; line-height:1.45;">
                <strong>Recommended Action:</strong> {live_score['action_recommendation']}
            </div>

            {holdout_pill_html}

            <div style="margin-top:0.7rem; padding-top:0.65rem; border-top:1px solid #21363E; display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.4rem; font-size:0.79rem; color:#94AEB8;">
                <span><strong>Card:</strong> {str(active_row['card4']).title()} {str(active_row['card6']).title()} &bull; <strong>Email:</strong> {email_disp}</span>
                <span><strong>Exploratory K-Means:</strong> <span style="color:{c_prof['badge_color']}; font-weight:600;">Cluster {live_score['cluster_id']} ({c_prof['short_name']})</span></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with cockpit_right:
    drivers_df = pd.DataFrame(live_score["top_drivers"])
    fig_drv = go.Figure(
        go.Bar(
            x=drivers_df["log_odds_contribution"][::-1],
            y=drivers_df["feature_label"][::-1],
            orientation="h",
            marker_color=[
                "#E07A5F" if v >= 0 else "#2BB3B1"
                for v in drivers_df["log_odds_contribution"][::-1]
            ],
            text=[f"{v:+.3f}" for v in drivers_df["log_odds_contribution"][::-1]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    max_abs = max(float(drivers_df["log_odds_contribution"].abs().max()), 0.5) * 1.32
    fig_drv.update_layout(
        title=dict(
            text="Why This Score? Top 5 Linear Feature Drivers (Coral = ↑ Risk, Teal = ↓ Risk)",
            font=dict(size=13, color="#E6EFF2"),
            x=0.0,
        ),
        xaxis=dict(
            title="Log-Odds Contribution (x_scaled × LR Coefficient)",
            range=[-max_abs, max_abs],
            zeroline=True,
            zerolinecolor="#52717C",
            zerolinewidth=1.5,
            gridcolor="#1D3037",
            tickfont=dict(color="#9EB8C0", size=11),
            title_font=dict(color="#9EB8C0", size=11),
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color="#E6EFF2", size=11.5),
        ),
        height=265,
        margin=dict(l=10, r=28, t=38, b=34),
        paper_bgcolor="#142126",
        plot_bgcolor="#142126",
        font=dict(color="#E6EFF2"),
    )
    st.plotly_chart(fig_drv, use_container_width=True)

st.write("")

# ---------------------------------------------------------------------------
# Main Workspace Tabs
# ---------------------------------------------------------------------------
tab_chat, tab_exec = st.tabs(
    [
        "💬 GenAI Manager Assistant (Interactive Q&A)",
        "📊 Executive Model Performance & Responsible AI",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: GenAI Manager Assistant (Chat)
# ---------------------------------------------------------------------------
with tab_chat:
    hdr_c1, hdr_c2, hdr_c3 = st.columns([2.4, 1.25, 0.85])
    with hdr_c1:
        st.markdown("#### ⚡ One-Click Manager Questions")
        st.caption("Click any question below to generate an executive explanation grounded in the active transaction and holdout metrics:")
    with hdr_c2:
        transcript_md = format_chat_transcript_markdown(
            chat_history=st.session_state.chat_history,
            score_res=live_score,
            tx_source_desc=tx_source_description,
            selected_model=selected_gemini_model,
        )
        st.download_button(
            label="📥 Export Transcript (.md)",
            data=transcript_md.encode("utf-8"),
            file_name=f"fraud_manager_chat_transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with hdr_c3:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    triggered_quick_prompt: Optional[str] = None
    qp_cols = st.columns(2)
    for idx, (btn_title, btn_sub, full_prompt_text) in enumerate(MANAGER_QUICK_PROMPTS):
        with qp_cols[idx % 2]:
            if st.button(
                f"{btn_title} — {btn_sub}",
                key=f"qp_btn_{idx}",
                help=full_prompt_text,
                use_container_width=True,
            ):
                triggered_quick_prompt = full_prompt_text

    if not active_api_key:
        st.info(
            "🔑 **To enable live Gemini responses:** Paste your free Google Gemini API key into the "
            "**Gemini AI Assistant Settings** section at the bottom of the left sidebar (or add `GEMINI_API_KEY` "
            "in Streamlit Secrets). All live ML scoring, threshold simulation, and feature charts above work offline.",
            icon="💡",
        )

    chat_container = st.container()
    typed_prompt = st.chat_input(
        f"Ask about {tx_source_description} ({live_score['probability_pct']:.1f}% risk @ {decision_threshold:.2f} cutoff), threshold economics, or Responsible AI..."
    )

    incoming_prompt = triggered_quick_prompt or typed_prompt

    with chat_container:
        if not st.session_state.chat_history and not incoming_prompt:
            with st.chat_message("assistant"):
                st.markdown(
                    f"Hello! I'm synced live with **{tx_source_description}** "
                    f"(**{live_score['probability_pct']:.1f}%** predicted fraud risk → **{live_score['decision_label']}** "
                    f"at your **{decision_threshold:.2f}** threshold, assigned to exploratory **Cluster {live_score['cluster_id']}**).\n\n"
                    "Click any **One-Click Manager Question** above or type your own question below!"
                )

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("model_used"):
                    st.caption(f"Model: `{msg['model_used']}` • Grounded in IEEE-CIS Holdout Metrics & Live Transaction Context")

        if incoming_prompt:
            st.session_state.chat_history.append({"role": "user", "content": incoming_prompt})
            with st.chat_message("user"):
                st.markdown(incoming_prompt)

            with st.chat_message("assistant"):
                if not active_api_key:
                    err_reply = (
                        "⚠️ **No `GEMINI_API_KEY` detected.** Paste your Google Gemini API key into the "
                        "password box at the bottom of the left sidebar (or in Streamlit Secrets) and click the prompt again."
                    )
                    st.warning(err_reply)
                    st.session_state.chat_history.append({"role": "assistant", "content": err_reply})
                else:
                    system_instruction = build_grounded_system_prompt(
                        score_res=live_score,
                        tx_df=active_tx_df,
                        tx_source_desc=tx_source_description,
                        actual_label=actual_holdout_label,
                        is_fallback=is_fallback_active,
                    )
                    with st.spinner(f"Analyzing with `{selected_gemini_model}`..."):
                        try:
                            reply_md, actual_model_used = generate_gemini_reply(
                                api_key=active_api_key,
                                selected_model=selected_gemini_model,
                                system_prompt=system_instruction,
                                chat_history=st.session_state.chat_history,
                            )
                            st.markdown(reply_md)
                            st.caption(
                                f"Model: `{actual_model_used}` • Grounded in IEEE-CIS Holdout Metrics & Live Transaction Context"
                            )
                            st.session_state.chat_history.append(
                                {
                                    "role": "assistant",
                                    "content": reply_md,
                                    "model_used": actual_model_used,
                                }
                            )
                        except Exception as api_err:
                            err_text = (
                                f"⚠️ **Gemini API Error:** `{api_err}`\n\n"
                                "If you hit a free-tier rate limit (`429`), switch the **Gemini Model** dropdown "
                                "in the left sidebar to `gemini-3.5-flash-lite` (or `gemini-2.5-flash-lite`) and retry."
                            )
                            st.error(err_text)
                            st.session_state.chat_history.append({"role": "assistant", "content": err_text})


# ---------------------------------------------------------------------------
# TAB 2: Executive Model & Responsible AI Summary
# ---------------------------------------------------------------------------
with tab_exec:
    st.markdown("### 📌 Holdout Benchmark KPIs (Chronological 80/20 Split @ `0.50` Cutoff)")
    st.caption(
        "**590,540** total IEEE-CIS transactions (**569,877** genuine | **20,663** fraudulent = **3.50%** base rate) • "
        "Chronological `TransactionDT` split: **472,432** Train / **118,108** Holdout Test (prevents temporal data leakage)."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    kpi_specs = [
        ("ROC-AUC", "0.779", "Overall rank-order separation across all cutoffs"),
        ("PR-AUC", "0.135", "~3.9× lift vs. 3.50% random baseline"),
        ("Recall @ 0.50", "77.9%", "Catches ~78 of every 100 real frauds (3,164 / 4,064)"),
        ("Precision @ 0.50", "7.0%", "~7 of 100 flagged alerts are true fraud (93 false alarms)"),
        ("F1-Score @ 0.50", "0.128", "Reflects balanced-class weight favouring fraud catch"),
    ]
    for col_obj, (lbl, val, sub) in zip([k1, k2, k3, k4, k5], kpi_specs):
        with col_obj:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        st.markdown("#### Holdout Confusion Matrix (`118,108` Test Transactions @ `0.50`)")
        st.markdown(
            """
            <div class="cm-grid">
                <div class="cm-cell cm-tn">
                    <div class="kpi-label">True Negatives (TN) • Approved Genuine</div>
                    <div class="kpi-value">71,987</div>
                    <div class="kpi-sub">63.1% of genuine customers pass frictionlessly</div>
                </div>
                <div class="cm-cell cm-fp">
                    <div class="kpi-label">False Positives (FP) • False Alarms</div>
                    <div class="kpi-value" style="color:#F3D382;">42,057</div>
                    <div class="kpi-sub">93.0% of the 45,221 flagged alerts are genuine buyers</div>
                </div>
                <div class="cm-cell cm-fn">
                    <div class="kpi-label">False Negatives (FN) • Missed Frauds</div>
                    <div class="kpi-value" style="color:#F4A088;">900</div>
                    <div class="kpi-sub">22.1% of actual frauds slip below the 0.50 cutoff</div>
                </div>
                <div class="cm-cell cm-tp">
                    <div class="kpi-label">True Positives (TP) • Caught Frauds</div>
                    <div class="kpi-value" style="color:#53D8D6;">3,164</div>
                    <div class="kpi-sub">77.9% recall out of 4,064 total holdout frauds</div>
                </div>
            </div>
            <div class="caveat-box" style="margin-top:0.8rem;">
                <strong>Why This Matters for Management:</strong> Auto-declining all <strong>45,221</strong> flagged
                checkouts would block <strong>42,057 legitimate customers</strong>. Model scores must route orders
                to low-friction step-up verification (3DS/OTP) or analyst review—never automatic rejection.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown("#### EDA Key Finding: Fraud Rate by Product Line (`ProductCD`)")
        eda_df = pd.DataFrame(
            {
                "ProductCD": ["C", "S", "H", "R", "W"],
                "Fraud Rate (%)": [11.7, 5.9, 4.8, 3.8, 2.0],
            }
        )
        fig_eda = go.Figure(
            go.Bar(
                x=eda_df["Fraud Rate (%)"][::-1],
                y=[f"Product {p}" for p in eda_df["ProductCD"][::-1]],
                orientation="h",
                marker_color=["#2BB3B1", "#389E9D", "#4F8A8B", "#D99B66", "#E07A5F"],
                text=[f"{v:.1f}%" for v in eda_df["Fraud Rate (%)"][::-1]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_eda.add_vline(
            x=3.5,
            line_dash="dash",
            line_color="#B2C8D0",
            annotation_text="3.5% Overall Avg",
            annotation_position="top right",
            annotation_font_color="#D8E8EC",
        )
        fig_eda.update_layout(
            xaxis=dict(
                title="Observed Fraud Rate (%)",
                range=[0, 14.2],
                gridcolor="#1D3037",
                tickfont=dict(color="#9EB8C0"),
                title_font=dict(color="#9EB8C0"),
            ),
            yaxis=dict(title="", tickfont=dict(color="#E6EFF2", size=12)),
            height=305,
            margin=dict(l=10, r=28, t=22, b=34),
            paper_bgcolor="#142126",
            plot_bgcolor="#142126",
            font=dict(color="#E6EFF2"),
        )
        st.plotly_chart(fig_eda, use_container_width=True)

    st.divider()
    st.markdown("### 🧭 Exploratory Unsupervised Clustering: K-Means (`k = 3`)")
    st.caption("Grouped on 6 standardized numeric behavioural signals: `['TransactionAmt', 'C1', 'C2', 'C13', 'D1', 'D15']`.")

    c0, c1, c2 = st.columns(3)
    for col_card, cid in zip([c0, c1, c2], [0, 1, 2]):
        cp = KMEANS_CLUSTER_PROFILES[cid]
        st.markdown if False else None
        with col_card:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top:3px solid {cp['badge_color']};">
                    <div class="kpi-label">Cluster {cid} &bull; {cp['share_pct']} of Dataset</div>
                    <div style="font-size:1.05rem; font-weight:700; color:#EFF7F9; margin-bottom:0.45rem;">{cp['short_name']}</div>
                    <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#CFE1E6; margin-bottom:0.35rem;">
                        <span><strong>Txns:</strong> {cp['transactions']:,}</span>
                        <span><strong>Frauds:</strong> {cp['frauds']:,}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#CFE1E6; margin-bottom:0.45rem;">
                        <span><strong>Weighted Fraud:</strong> <span style="color:{cp['badge_color']}; font-weight:700;">{cp['weighted_fraud_rate_pct']:.2f}%</span></span>
                        <span><strong>Avg Basket:</strong> ${cp['avg_amount']:.2f}</span>
                    </div>
                    <div class="kpi-sub">{cp['summary']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="caveat-box" style="margin-top:0.85rem;">
            <strong>Crucial Methodological Caveat:</strong> K-Means clustering is <strong>strictly exploratory</strong>.
            It surfaces natural transaction regimes (such as small-basket high-velocity Cluster 1 vs. mature-tenure Cluster 2)
            and <strong>does NOT classify or predict fraud</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### 💼 Managerial Business Recommendations")
    r1, r2, r3 = st.columns(3)
    recs = [
        (
            "1. Risk-Review Signal, Never Auto-Reject",
            "Pair Logistic Regression probabilities with existing rules to trigger step-up authentication (3DS/OTP) or analyst review—preventing costly false declines on legitimate customers.",
        ),
        (
            "2. Dynamic Threshold Economics",
            "Adjust the review threshold dynamically using the simulator based on analyst queue capacity, customer friction / churn cost, and product-line chargeback exposure.",
        ),
        (
            "3. Continuous Drift & Performance Monitoring",
            "Monitor rolling precision, recall, PR-AUC, and feature drift across time windows, retraining regularly as adversarial fraud patterns shift.",
        ),
    ]
    for r_col, (r_title, r_body) in zip([r1, r2, r3], recs):
        with r_col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div style="font-weight:700; font-size:0.95rem; margin-bottom:0.35rem; color:#53D8D6;">{r_title}</div>
                    <div class="kpi-sub" style="font-size:0.84rem; color:#C6D9DF;">{r_body}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("### ⚖️ 4-Pillar Responsible AI Governance Matrix")
    g1, g2 = st.columns(2)
    pillars = [
        (
            "1. Bias & Customer Friction",
            "At the 0.50 cutoff (7.0% precision), 93% of alerts are genuine buyers (42,057 FPs). Proxy fields (issuer region card3, billing region addr1, email domain, ProductCD) could unfairly burden legitimate segments if auto-blocked.",
            "Enforce human-in-the-loop review or low-friction step-up verification (never automated hard declines), expose transparent threshold controls, and audit false-positive rates across segments.",
        ),
        (
            "2. Privacy & Data Minimisation",
            "Transmitting raw cardholder PII (card numbers/PANs, full names, street addresses, personal emails, device IPs) to external GenAI APIs violates PCI-DSS and privacy standards.",
            "Strict PII redaction: pipeline and Gemini prompts only ingest tokenised/domain-level metadata (P_emaildomain, anonymised C/D aggregates), secrets stay out of Git, and system rules forbid requesting PII.",
        ),
        (
            "3. Hallucination Control",
            "Unconstrained LLMs can fabricate accuracy metrics, invent unsupported causal narratives, or misrepresent exploratory K-Means clusters as fraud classifiers.",
            "Low-temperature (T=0.2) generation locked to a strict Ground-Truth System Prompt injecting exact holdout metrics and live pipeline math while forbidding invented figures.",
        ),
        (
            "4. Explainability & Feature Opacity",
            "Risk teams and dispute analysts need auditable alert rationales, yet IEEE-CIS counting (C1–C13) and timedelta (D1–D15) features have masked real-world definitions.",
            "Extract exact per-transaction linear log-odds contributions (x_scaled × lr.coef_) directly from the Scikit-Learn pipeline while explicitly disclosing C*/D* feature anonymisation.",
        ),
    ]
    for idx, (p_title, p_risk, p_guard) in enumerate(pillars):
        target_col = g1 if idx % 2 == 0 else g2
        with target_col:
            st.markdown(
                f"""
                <div class="rai-card" style="margin-bottom:0.85rem;">
                    <div style="font-size:0.98rem; font-weight:700; color:#EFF7F9; margin-bottom:0.45rem;">{p_title}</div>
                    <div style="font-size:0.82rem; color:#C5D8DE; margin-bottom:0.45rem; line-height:1.45;">
                        <strong style="color:#F4A088;">Risk:</strong> {p_risk}
                    </div>
                    <div style="font-size:0.82rem; color:#C5D8DE; line-height:1.45;">
                        <strong style="color:#53D8D6;">Safeguard:</strong> {p_guard}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
