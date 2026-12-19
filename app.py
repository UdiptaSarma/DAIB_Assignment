"""
Managerial Fraud Analytics Studio — Layout C (Guided 3-Column Storyboard Wizard)
IEEE-CIS E-Commerce Fraud Detection — Problem Statement F5: "Which card transactions are fraudulent?"

Built with Streamlit, Scikit-Learn, Plotly, and Google Gemini API (`google-genai` SDK).
"""

from __future__ import annotations

import math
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
    "W": "Product W — Retail / Web (~2.0% fraud)",
    "C": "Product C — Digital / Intl (~11.7% fraud)",
    "S": "Product S — Services (~5.9% fraud)",
    "H": "Product H — Home / Gift (~4.8% fraud)",
    "R": "Product R — Recurring (~3.8% fraud)",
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
    "TransactionAmt": "Amount",
    "card1": "Card Token (card1)",
    "card2": "Bank Group (card2)",
    "card3": "Issuer Region (card3)",
    "card5": "Card Tier (card5)",
    "addr1": "Billing Region (addr1)",
    "dist1": "Distance (dist1)",
    "C1": "Entity Count (C1)",
    "C2": "Velocity Count (C2)",
    "C13": "Card History Count (C13)",
    "D1": "Card Age Days (D1)",
    "D2": "Purchase Gap (D2)",
    "D3": "Recent Txn Gap (D3)",
    "D4": "Account Age (D4)",
    "D10": "Payment Age (D10)",
    "D15": "Account Tenure (D15)",
    "day_bin": "Day Index (day_bin)",
    "hour_bin": "Hour of Day",
    "ProductCD": "Product Category",
    "card4": "Card Network",
    "card6": "Card Funding",
    "P_emaildomain": "Email Domain",
}

# 4 Visual Preset Tiles in Column 1
FEATURED_PRESETS: List[Tuple[str, int, str]] = [
    ("⚠️ True Fraud", 3459432, "Txn #3459432: $33.26 Product C caught at 82.4%"),
    ("🚨 False Alarm", 3459446, "Txn #3459446: Genuine buyer flagged at 91.2%"),
    ("📉 Missed Fraud", 3459468, "Txn #3459468: Actual fraud scoring 39.4% (<0.50)"),
    ("🛡️ Safe Buyer", 3459439, "Txn #3459439: 615-day customer approved at 21.9%"),
]

KMEANS_CLUSTER_PROFILES: Dict[int, Dict[str, Any]] = {
    0: {
        "short_name": "Mainstream Volume",
        "name": "Cluster 0 — Mainstream General Volume",
        "transactions": 435772,
        "share_pct": "73.8%",
        "frauds": 18478,
        "weighted_fraud_rate_pct": 0.88,
        "avg_amount": 142.08,
        "badge_color": "#60A5FA",
        "summary": "Largest volume group (73.8% of dataset), moderate basket size ($142.08 avg), baseline weighted fraud rate (0.88%).",
    },
    1: {
        "short_name": "High-Velocity Outlier",
        "name": "Cluster 1 — High-Velocity Small-Basket Outlier",
        "transactions": 906,
        "share_pct": "0.15%",
        "frauds": 109,
        "weighted_fraud_rate_pct": 2.66,
        "avg_amount": 46.35,
        "badge_color": "#F59E0B",
        "summary": "Small anomalous cohort (906 txns), elevated C-count activity, smaller basket ($46.35 avg), highest weighted fraud rate (2.66%).",
    },
    2: {
        "short_name": "Established Tenure",
        "name": "Cluster 2 — Established Long-Tenure Segment",
        "transactions": 153862,
        "share_pct": "26.1%",
        "frauds": 2076,
        "weighted_fraud_rate_pct": 0.27,
        "avg_amount": 115.58,
        "badge_color": "#14B8A6",
        "summary": "Longer account history deltas (D1/D15), $115.58 avg basket, lowest weighted fraud rate (0.27%).",
    },
}

# 4 Stacked Quick-Prompt Rows in Column 3 (matching academic report Section 7 prompts)
MANAGER_QUICK_PROMPTS: List[Tuple[str, str]] = [
    (
        "✨ Why was this transaction flagged or approved?   →",
        "Explain why this specific transaction was flagged or approved and what our fraud review team should do next.",
    ),
    (
        "✨ 7% precision vs. 77.9% recall business impact   →",
        "Our precision is only 7% while recall is 77.9%. Explain in plain business terms what this means for customer friction and manual review costs.",
    ),
    (
        "✨ Trade-off of raising threshold above 0.50       →",
        "If we raise the alert threshold above 0.50 to reduce false alarms, what trade-off do we face?",
    ),
    (
        "✨ K-Means peers & 4 Responsible AI risks          →",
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
# Page Setup & Layout C Slate-Navy + Mint-Teal Studio Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Managerial Fraud Analytics Studio",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(raw_html: str) -> None:
    """Render HTML cleanly without CommonMark 4-space indentation turning tags into code blocks."""
    cleaned = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


render_html(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 10%, #132036 0%, #0E1624 60%, #0B121E 100%);
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background-color: #111B2D;
        border-right: 1px solid #22324C;
    }
    .block-container {
        padding-top: 3.3rem !important;
        padding-bottom: 1.8rem;
        max-width: 1440px;
    }

    /* Style bordered st.container(border=True) as Layout C Studio Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #152033;
        border: 1px solid #253652 !important;
        border-radius: 14px !important;
        padding: 0.35rem 0.45rem !important;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
    }

    /* Studio Top Bar */
    .studio-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.8rem;
        background-color: #131E30;
        border: 1px solid #243550;
        border-radius: 14px;
        padding: 0.85rem 1.25rem;
        margin-bottom: 0.85rem;
    }
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .brand-icon {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: rgba(20, 184, 166, 0.16);
        border: 1px solid rgba(20, 184, 166, 0.5);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
    }
    .brand-title {
        font-size: 1.28rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .brand-sub {
        font-size: 0.77rem;
        color: #94A3B8;
        margin: 0;
    }
    .kpi-pills-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .micro-pill {
        background-color: #1A283F;
        border: 1px solid #2B3E5E;
        color: #CBD5E1;
        padding: 0.28rem 0.68rem;
        border-radius: 8px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .micro-pill strong {
        color: #2DD4BF;
    }

    /* Step Headers inside the 3 Wizard Columns */
    .wizard-header {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding-bottom: 0.65rem;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid #23334E;
    }
    .wizard-circle {
        width: 27px;
        height: 27px;
        border-radius: 50%;
        background: linear-gradient(135deg, #14B8A6 0%, #0D9488 100%);
        color: #071318;
        font-weight: 800;
        font-size: 0.84rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .wizard-title {
        font-size: 1.0rem !important;
        font-weight: 700 !important;
        color: #F1F5F9 !important;
        margin: 0 !important;
        line-height: 1.25 !important;
    }

    /* Read-only 2x2 Input Summary Tiles in Column 1 */
    .input-grid-2x2 {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.55rem;
        margin: 0.45rem 0 0.75rem 0;
    }
    .input-tile {
        background-color: #101929;
        border: 1px solid #243552;
        border-radius: 9px;
        padding: 0.52rem 0.7rem;
    }
    .input-tile-lbl {
        font-size: 0.69rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #8496AE;
        margin-bottom: 0.12rem;
    }
    .input-tile-val {
        font-size: 0.9rem;
        font-weight: 600;
        color: #F1F5F9;
    }

    /* Threshold Trade-Off Callout Pill */
    .policy-note {
        background-color: rgba(245, 158, 11, 0.11);
        border: 1px solid rgba(245, 158, 11, 0.38);
        color: #FCD34D;
        border-radius: 9px;
        padding: 0.52rem 0.75rem;
        font-size: 0.79rem;
        text-align: center;
        font-weight: 500;
        margin-top: 0.25rem;
    }

    /* Peer Group Card in Column 2 */
    .peer-card {
        background-color: #101929;
        border: 1px solid #243652;
        border-radius: 11px;
        padding: 0.72rem 0.9rem;
        margin: 0.55rem 0 0.85rem 0;
    }
    .peer-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #E2E8F0;
        margin-bottom: 0.18rem;
    }
    .peer-stats {
        font-size: 0.8rem;
        color: #94A3B8;
    }

    /* Key Risk Drivers Horizontal Bars in Column 2 */
    .driver-item {
        margin-bottom: 0.52rem;
    }
    .driver-top {
        display: flex;
        justify-content: space-between;
        font-size: 0.79rem;
        margin-bottom: 0.2rem;
    }
    .driver-track {
        width: 100%;
        height: 9px;
        background-color: #0E1625;
        border-radius: 999px;
        overflow: hidden;
        border: 1px solid #1F304A;
    }
    .driver-bar-risk {
        height: 100%;
        background: linear-gradient(90deg, #F59E0B, #FB923C);
        border-radius: 999px;
    }
    .driver-bar-safe {
        height: 100%;
        background: linear-gradient(90deg, #14B8A6, #2DD4BF);
        border-radius: 999px;
    }

    /* Executive Recommendation Card in Column 3 */
    .exec-rec-box {
        background: linear-gradient(135deg, rgba(20, 184, 166, 0.13) 0%, rgba(15, 35, 48, 0.55) 100%);
        border: 1px solid rgba(20, 184, 166, 0.35);
        border-left: 4px solid #14B8A6;
        border-radius: 11px;
        padding: 0.85rem 1rem;
        margin: 0.35rem 0 0.55rem 0;
        font-size: 0.83rem;
        color: #E2E8F0;
        line-height: 1.48;
    }
    .exec-rec-title {
        color: #2DD4BF;
        font-weight: 700;
        font-size: 0.88rem;
        margin-bottom: 0.38rem;
    }

    /* Tab 2 Executive Cards */
    .kpi-card {
        background-color: #152033;
        border: 1px solid #253652;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.73rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 0.28rem;
        line-height: 1.35;
    }
    .cm-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.7rem;
        margin-top: 0.4rem;
    }
    .cm-cell {
        border-radius: 11px;
        padding: 0.85rem 1rem;
        border: 1px solid #253652;
        background-color: #152033;
    }
    .cm-tp { border-left: 4px solid #14B8A6; }
    .cm-tn { border-left: 4px solid #3B82F6; }
    .cm-fp { border-left: 4px solid #F59E0B; }
    .cm-fn { border-left: 4px solid #F43F5E; }
    .caveat-box {
        background-color: rgba(20, 184, 166, 0.09);
        border: 1px solid rgba(20, 184, 166, 0.35);
        border-left: 4px solid #14B8A6;
        border-radius: 10px;
        padding: 0.78rem 1.05rem;
        font-size: 0.84rem;
        color: #CBD5E1;
        margin: 0.65rem 0;
        line-height: 1.45;
    }
    .rai-card {
        background-color: #152033;
        border: 1px solid #253652;
        border-top: 3px solid #14B8A6;
        border-radius: 11px;
        padding: 1rem 1.15rem;
        height: 100%;
    }

    /* Segmented Top Tabs Polish */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }
    </style>
    """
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
# Formatting, SVG Radial Gauge, Inference & Attribution Helpers
# ---------------------------------------------------------------------------
def format_hour_short(hour_val: int) -> str:
    h = int(hour_val) % 24
    period = "AM" if h < 12 else "PM"
    h12 = 12 if h % 12 == 0 else h % 12
    return f"{h12}:00 {period}"


def _humanize_feature_name(feat_out_name: str, row_series: pd.Series, medians: Dict[str, float]) -> str:
    if feat_out_name.startswith("num__"):
        col = feat_out_name.replace("num__", "", 1)
        friendly = PLAIN_FEATURE_NAMES.get(col, col)
        raw_val = row_series.get(col, np.nan)
        if pd.isna(raw_val):
            return f"{friendly} (median {medians.get(col, 0):.0f})"
        if col == "TransactionAmt":
            return f"Amount (${float(raw_val):,.2f})"
        if col == "hour_bin":
            return f"{format_hour_short(int(float(raw_val)))} Transaction Hour"
        if col in {"day_bin", "card1", "card2", "card3", "card5", "addr1"}:
            return f"{friendly} ({int(float(raw_val))})"
        return f"{friendly} ({float(raw_val):.1f})"

    if feat_out_name.startswith("cat__"):
        rest = feat_out_name.replace("cat__", "", 1)
        for cat_col in CAT_COLS:
            prefix = f"{cat_col}_"
            if rest.startswith(prefix):
                cat_val = rest[len(prefix):]
                if cat_col == "ProductCD":
                    return f"Product {cat_val} Category"
                if cat_col == "P_emaildomain":
                    return f"Email ({cat_val})"
                if cat_col == "card4":
                    return f"Network ({cat_val.title()})"
                if cat_col == "card6":
                    return f"Card ({cat_val.title()})"
        return rest
    return feat_out_name


def build_semicircular_gauge_html(
    prob_pct: float,
    is_flagged: bool,
    threshold: float,
    actual_label: Optional[int],
) -> str:
    """Build a crisp SVG semicircular arc gauge matching Layout C."""
    radius = 82.0
    circumference_half = math.pi * radius  # ~257.61
    clamped = max(0.0, min(100.0, prob_pct))
    dash_filled = (clamped / 100.0) * circumference_half

    # Compute threshold marker dot on the semicircle (angle pi -> 0 from left to right)
    t_clamped = max(0.0, min(1.0, threshold))
    angle = math.pi * (1.0 - t_clamped)
    cx, cy = 120.0, 104.0
    tx = cx + radius * math.cos(angle)
    ty = cy - radius * math.sin(angle)

    arc_color = "#F59E0B" if is_flagged else "#14B8A6"
    status_text = "Flagged for Review" if is_flagged else "Approved (Below Cutoff)"
    status_color = "#FBBF24" if is_flagged else "#2DD4BF"

    gt_pill = ""
    if actual_label is not None:
        outcomes = {
            (1, True): ("Ground Truth: Caught Fraud (TP)", "rgba(16,185,129,0.16)", "#34D399", "rgba(16,185,129,0.45)"),
            (1, False): ("Ground Truth: Missed Fraud (FN)", "rgba(244,63,94,0.16)", "#FB7185", "rgba(244,63,94,0.45)"),
            (0, True): ("Ground Truth: False Alarm on Genuine (FP)", "rgba(245,158,11,0.16)", "#FCD34D", "rgba(245,158,11,0.45)"),
            (0, False): ("Ground Truth: Genuine Approved (TN)", "rgba(59,130,246,0.16)", "#93C5FD", "rgba(59,130,246,0.45)"),
        }
        txt, bg, fg, brd = outcomes[(actual_label, is_flagged)]
        gt_pill = (
            f'<div style="margin-top:0.45rem;">'
            f'<span style="display:inline-block; background:{bg}; color:{fg}; border:1px solid {brd}; '
            f'padding:0.2rem 0.72rem; border-radius:999px; font-size:0.75rem; font-weight:600;">{txt}</span>'
            f'</div>'
        )

    return f"""
    <div style="text-align:center; padding:0.2rem 0 0.35rem 0;">
        <svg viewBox="0 0 240 128" style="width:100%; max-width:255px; height:auto; overflow:visible;">
            <path d="M 38 104 A 82 82 0 0 1 202 104"
                  fill="none" stroke="#22324B" stroke-width="15" stroke-linecap="round"/>
            <path d="M 38 104 A 82 82 0 0 1 202 104"
                  fill="none" stroke="{arc_color}" stroke-width="15" stroke-linecap="round"
                  stroke-dasharray="{dash_filled:.2f} {circumference_half:.2f}"/>
            <circle cx="{tx:.2f}" cy="{ty:.2f}" r="5.5" fill="#F8FAFC" stroke="#0E1624" stroke-width="2.2">
                <title>Policy Threshold: {threshold:.2f}</title>
            </circle>
            <text x="120" y="83" text-anchor="middle" fill="#F8FAFC" font-size="31" font-weight="800" font-family="sans-serif">
                {prob_pct:.1f}%
            </text>
            <text x="120" y="104" text-anchor="middle" fill="#94A3B8" font-size="13" font-weight="500" font-family="sans-serif">
                Risk (Cutoff {threshold*100:.0f}%)
            </text>
        </svg>
        <div style="font-size:0.9rem; font-weight:700; color:{status_color}; margin-top:-0.15rem;">
            {status_text}
        </div>
        {gt_pill}
    </div>
    """


def score_single_transaction(
    lr_pipeline: Any,
    km_bundle: Dict[str, Any],
    tx_df: pd.DataFrame,
    threshold: float,
    medians: Dict[str, float],
) -> Dict[str, Any]:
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
    max_abs_c = max(float(np.abs(contributions[top_indices]).max()), 0.01)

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
                "bar_width_pct": round(min(100.0, max(8.0, (abs(c_val) / max_abs_c) * 100.0)), 1),
                "direction": "Pushes Risk Up (+)" if c_val >= 0 else "Pulls Risk Down (-)",
            }
        )

    km_cols = km_bundle.get("cols", KM_COLS)
    x_km = km_bundle["scaler"].transform(km_bundle["imputer"].transform(tx_df[km_cols]))
    cluster_id = int(km_bundle["kmeans"].predict(x_km)[0])
    cluster_profile = KMEANS_CLUSTER_PROFILES.get(cluster_id, KMEANS_CLUSTER_PROFILES[0])

    if flagged:
        if prob >= 0.80:
            action_rec = "Step-up verification (3DS / OTP) + priority analyst review recommended. Do NOT auto-reject."
        else:
            action_rec = "Low-friction step-up verification (OTP / email check) recommended before settlement."
    else:
        action_rec = "Approve transaction frictionlessly under standard post-authorisation monitoring."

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
Speak in concise, structured, executive-ready business language (using short bullet points) tailored to risk managers, payment operations leads, and academic evaluators.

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

=== 2. LIVE ACTIVE TRANSACTION STATE ({artifact_note}) ===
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
1. Anti-Hallucination: NEVER invent dataset statistics, accuracy figures, dollar losses, or feature importances outside the numbers provided above.
2. Bias & False-Positive Customer Friction: Always remind managers that `class_weight='balanced'` boosts recall (77.9%) at the expense of precision (7.0% at 0.50 threshold — 93% of alerts are genuine customers). Automatic declines would cause severe customer friction and potential disparate impact across regions (`card3`, `addr1`), email providers, or product lines (`ProductCD`).
3. Privacy & PII Protection: Never ask users to paste raw card numbers (PANs), CVVs, full customer names, street addresses, or personal emails.
4. Explainability & Feature Opacity: Cite the exact linear log-odds contributions above when explaining a score, and explicitly disclose that `C1..C13` and `D1..D15` are proprietary anonymised IEEE-CIS variables whose exact real-world definitions are masked.
"""


def resolve_gemini_api_key(override_key: str) -> Tuple[Optional[str], str]:
    if override_key and override_key.strip():
        return override_key.strip(), "Manual Override"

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
        f"- **Active Transaction**: {tx_source_desc}",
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
# Load Cached Models & Session State
# ---------------------------------------------------------------------------
lr_pipeline, km_bundle, training_medians, is_fallback_active = load_ml_artifacts()
sample_df = load_sample_transactions(is_fallback_active)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "selected_sample_idx" not in st.session_state:
    st.session_state.selected_sample_idx = 0
if "gemini_model_choice" not in st.session_state:
    st.session_state.gemini_model_choice = GEMINI_MODEL_OPTIONS[0]
if "api_key_override" not in st.session_state:
    st.session_state.api_key_override = ""

id_to_row_idx: Dict[int, int] = {
    int(row["TransactionID"]): int(i) for i, row in sample_df.iterrows()
}

# Optional collapsed sidebar mirror for evaluators looking in the sidebar
with st.sidebar:
    st.markdown("### ⚙️ Studio Settings")
    if is_fallback_active:
        st.warning("Fallback dummy artifacts active.", icon="⚠️")
    else:
        st.success("Real IEEE-CIS trained models active.")
    st.selectbox(
        "Gemini Model",
        options=GEMINI_MODEL_OPTIONS,
        key="gemini_model_choice",
    )
    st.text_input(
        "Gemini API Key (optional override)",
        type="password",
        key="api_key_override",
        placeholder="Paste AIza... key if needed",
    )


# ---------------------------------------------------------------------------
# Studio Top Bar (Layout C Header + 4 Holdout KPI Micro-Pills)
# ---------------------------------------------------------------------------
render_html(
    """
    <div class="studio-topbar">
        <div class="brand-wrap">
            <div class="brand-icon">🛡️</div>
            <div>
                <div class="brand-title">Managerial Fraud Analytics Studio</div>
                <div class="brand-sub">IEEE-CIS E-Commerce Card Fraud Detection (Problem Statement F5)</div>
            </div>
        </div>
        <div class="kpi-pills-row">
            <span class="micro-pill">ROC-AUC <strong>0.779</strong></span>
            <span class="micro-pill">Recall <strong>77.9%</strong></span>
            <span class="micro-pill">Precision <strong>7.0%</strong></span>
            <span class="micro-pill"><strong>590.5k</strong> Txns</span>
        </div>
    </div>
    """
)

if is_fallback_active:
    st.warning(
        "⚠️ **Fallback Mode Active:** Running on synthetic dummy artifacts from `create_dummy_artifacts.py`. "
        "Place real `fraud_lr_pipeline.joblib` and `fraud_kmeans_bundle.joblib` in the app root for real holdout scoring."
    )

tab_studio, tab_gov = st.tabs(
    [
        "🎛️ Live Risk Simulator & AI",
        "📊 Holdout KPIs & Responsible AI Governance",
    ]
)

# ===========================================================================
# TAB 1: LAYOUT C — 3-COLUMN GUIDED STORYBOARD WIZARD
# ===========================================================================
with tab_studio:
    col1, col2, col3 = st.columns([1.05, 1.12, 1.23], gap="medium")

    # -----------------------------------------------------------------------
    # COLUMN 1: 1. Select & Simulate Policy
    # -----------------------------------------------------------------------
    with col1:
        with st.container(border=True):
            render_html(
                """
                <div class="wizard-header">
                    <span class="wizard-circle">1</span>
                    <div class="wizard-title">1. Select &amp; Simulate Policy</div>
                </div>
                """
            )

            # 2x2 Preset Archetype Tiles
            cur_tid = int(sample_df.iloc[st.session_state.selected_sample_idx]["TransactionID"])
            p_cols = st.columns(2)
            for p_i, (p_label, p_tid, p_tip) in enumerate(FEATURED_PRESETS):
                if p_tid in id_to_row_idx:
                    is_sel = (cur_tid == p_tid) and (st.session_state.get("scenario_mode", "Holdout Case") == "Holdout Case")
                    btn_type = "primary" if is_sel else "secondary"
                    with p_cols[p_i % 2]:
                        if st.button(
                            f"{p_label} {'✓' if is_sel else ''}".strip(),
                            key=f"preset_{p_tid}",
                            help=p_tip,
                            type=btn_type,
                            use_container_width=True,
                        ):
                            st.session_state.selected_sample_idx = id_to_row_idx[p_tid]
                            st.session_state.scenario_mode = "Holdout Case"
                            st.rerun()

            scenario_mode = st.radio(
                "Input Mode",
                options=["Holdout Case", "Custom What-If"],
                horizontal=True,
                key="scenario_mode",
                label_visibility="collapsed",
            )

            actual_holdout_label: Optional[int] = None
            tx_source_description: str = ""

            if scenario_mode == "Holdout Case":
                option_labels: List[str] = []
                for idx, r in sample_df.iterrows():
                    tid = int(r["TransactionID"])
                    tag = "Fraud" if int(r["isFraud"]) == 1 else "Genuine"
                    option_labels.append(
                        f"#{tid} • ${float(r['TransactionAmt']):,.2f} • Prod {r['ProductCD']} [{tag}]"
                    )

                selected_idx = st.selectbox(
                    "Holdout Test Record (25 cases)",
                    options=list(range(len(sample_df))),
                    format_func=lambda i: option_labels[i],
                    key="selected_sample_idx",
                )
                selected_row = sample_df.iloc[selected_idx]
                actual_holdout_label = int(selected_row["isFraud"])
                tid_val = int(selected_row["TransactionID"])

                tweak_holdout = st.toggle(
                    "✏️ Edit inputs ('What-If' on this record)",
                    value=False,
                    key="tweak_holdout_toggle",
                )

                if not tweak_holdout:
                    active_tx_df = sample_df.iloc[[selected_idx]][ALL_FEATURES].copy()
                    tx_source_description = f"Holdout Txn #{tid_val}"
                    r0 = active_tx_df.iloc[0]
                    card_disp = f"{str(r0['card4']).title()} {str(r0['card6']).title()}"
                    hr_disp = format_hour_short(int(float(r0["hour_bin"])))
                    render_html(
                        f"""
                        <div class="input-grid-2x2">
                            <div class="input-tile">
                                <div class="input-tile-lbl">Amount</div>
                                <div class="input-tile-val">${float(r0['TransactionAmt']):,.2f}</div>
                            </div>
                            <div class="input-tile">
                                <div class="input-tile-lbl">Category</div>
                                <div class="input-tile-val">Product {r0['ProductCD']}</div>
                            </div>
                            <div class="input-tile">
                                <div class="input-tile-lbl">Payment Method</div>
                                <div class="input-tile-val">{card_disp}</div>
                            </div>
                            <div class="input-tile">
                                <div class="input-tile-lbl">Transaction Time</div>
                                <div class="input-tile-val">{hr_disp}</div>
                            </div>
                        </div>
                        """
                    )
                else:
                    base_dict = selected_row[ALL_FEATURES].to_dict()
                    ic1, ic2 = st.columns(2)
                    with ic1:
                        base_dict["TransactionAmt"] = st.number_input(
                            "Amount ($)", 0.01, 50000.0, float(base_dict["TransactionAmt"]), step=5.0
                        )
                    with ic2:
                        cur_p = str(base_dict["ProductCD"]) if pd.notna(base_dict["ProductCD"]) else "W"
                        base_dict["ProductCD"] = st.selectbox(
                            "Category", PRODUCT_CATEGORIES,
                            index=PRODUCT_CATEGORIES.index(cur_p) if cur_p in PRODUCT_CATEGORIES else 0,
                        )
                    ic3, ic4 = st.columns(2)
                    with ic3:
                        cur_c4 = str(base_dict["card4"]) if pd.notna(base_dict["card4"]) else "visa"
                        base_dict["card4"] = st.selectbox(
                            "Network", CARD4_OPTIONS,
                            index=CARD4_OPTIONS.index(cur_c4) if cur_c4 in CARD4_OPTIONS else 0,
                        )
                    with ic4:
                        cur_c6 = str(base_dict["card6"]) if pd.notna(base_dict["card6"]) else "debit"
                        base_dict["card6"] = st.selectbox(
                            "Card Type", CARD6_OPTIONS,
                            index=CARD6_OPTIONS.index(cur_c6) if cur_c6 in CARD6_OPTIONS else 0,
                        )
                    base_dict["hour_bin"] = st.slider(
                        "Hour of Day (0–23h)", 0, 23, int(float(base_dict["hour_bin"]))
                    )
                    active_tx_df = pd.DataFrame([base_dict])[ALL_FEATURES]
                    actual_holdout_label = None
                    tx_source_description = f"What-If Edit (#{tid_val})"

            else:
                ic1, ic2 = st.columns(2)
                with ic1:
                    m_amt = st.number_input(
                        "Amount ($)", 0.01, 50000.0, float(training_medians["TransactionAmt"]), step=10.0
                    )
                with ic2:
                    m_prod = st.selectbox(
                        "Product Line", PRODUCT_CATEGORIES, index=1,
                        format_func=lambda k: f"Product {k}",
                    )
                ic3, ic4 = st.columns(2)
                with ic3:
                    m_card4 = st.selectbox("Card Network", CARD4_OPTIONS, index=0)
                with ic4:
                    m_card6 = st.selectbox("Funding Type", CARD6_OPTIONS, index=1)

                ic5, ic6 = st.columns(2)
                with ic5:
                    m_email_sel = st.selectbox("Email Domain", EMAIL_OPTIONS, index=0)
                    m_email = np.nan if m_email_sel == "(Missing / Blank)" else m_email_sel
                with ic6:
                    m_hour = st.number_input("Hour (0–23)", 0, 23, int(training_medians["hour_bin"]))

                with st.expander("⚙️ Advanced Technical Signals (C* / D* / Card)"):
                    a1, a2 = st.columns(2)
                    with a1:
                        m_card1 = st.number_input("card1", 100.0, 25000.0, float(training_medians["card1"]), step=10.0)
                        m_card2 = st.number_input("card2", 100.0, 700.0, float(training_medians["card2"]), step=1.0)
                        m_card3 = st.number_input("card3 (150=US,185=Intl)", 100.0, 250.0, float(training_medians["card3"]), step=1.0)
                        m_card5 = st.number_input("card5", 100.0, 300.0, float(training_medians["card5"]), step=1.0)
                        m_addr1 = st.number_input("addr1", 100.0, 600.0, float(training_medians["addr1"]), step=1.0)
                        m_dist1 = st.number_input("dist1", 0.0, 10000.0, float(training_medians["dist1"]), step=5.0)
                        m_c1 = st.number_input("C1", 0.0, 5000.0, float(training_medians["C1"]), step=1.0)
                        m_c2 = st.number_input("C2", 0.0, 5000.0, float(training_medians["C2"]), step=1.0)
                    with a2:
                        m_c13 = st.number_input("C13", 0.0, 5000.0, float(training_medians["C13"]), step=1.0)
                        m_d1 = st.number_input("D1", 0.0, 1000.0, float(training_medians["D1"]), step=1.0)
                        m_d2 = st.number_input("D2", 0.0, 1000.0, float(training_medians["D2"]), step=1.0)
                        m_d3 = st.number_input("D3", 0.0, 1000.0, float(training_medians["D3"]), step=1.0)
                        m_d4 = st.number_input("D4", 0.0, 1000.0, float(training_medians["D4"]), step=1.0)
                        m_d10 = st.number_input("D10", 0.0, 1000.0, float(training_medians["D10"]), step=1.0)
                        m_d15 = st.number_input("D15", 0.0, 1000.0, float(training_medians["D15"]), step=1.0)
                        m_day = st.number_input("day_bin", 0, 365, int(training_medians["day_bin"]))

                manual_record = {
                    "TransactionAmt": m_amt, "card1": m_card1, "card2": m_card2, "card3": m_card3,
                    "card5": m_card5, "addr1": m_addr1, "dist1": m_dist1, "C1": m_c1, "C2": m_c2,
                    "C13": m_c13, "D1": m_d1, "D2": m_d2, "D3": m_d3, "D4": m_d4, "D10": m_d10,
                    "D15": m_d15, "day_bin": m_day, "hour_bin": m_hour, "ProductCD": m_prod,
                    "card4": m_card4, "card6": m_card6, "P_emaildomain": m_email,
                }
                active_tx_df = pd.DataFrame([manual_record])[ALL_FEATURES]
                tx_source_description = f"Custom Case (${m_amt:,.2f}, Prod {m_prod})"

            # Policy Threshold Slider & Dynamic Trade-off Note
            decision_threshold = st.slider(
                f"Policy Threshold: {st.session_state.get('policy_thresh_slider', 0.50):.2f}",
                min_value=0.05,
                max_value=0.95,
                value=0.50,
                step=0.01,
                key="policy_thresh_slider",
            )

            if abs(decision_threshold - 0.50) < 0.015:
                policy_note_text = "Catches 77.9% of fraud • 93.0% false alarms (0.50 benchmark)"
            elif decision_threshold > 0.50:
                policy_note_text = f"Stricter ({decision_threshold:.2f}): Cuts false alarms, but misses more fraud"
            else:
                policy_note_text = f"Aggressive ({decision_threshold:.2f}): Catches more fraud, higher review load"

            render_html(f'<div class="policy-note">{policy_note_text}</div>')

    # Run Live Scoring
    live_score = score_single_transaction(
        lr_pipeline=lr_pipeline,
        km_bundle=km_bundle,
        tx_df=active_tx_df,
        threshold=decision_threshold,
        medians=training_medians,
    )

    # -----------------------------------------------------------------------
    # COLUMN 2: 2. Score & Plain-English Drivers
    # -----------------------------------------------------------------------
    with col2:
        with st.container(border=True):
            render_html(
                """
                <div class="wizard-header">
                    <span class="wizard-circle">2</span>
                    <div class="wizard-title">2. Score &amp; Plain-English Drivers</div>
                </div>
                """
            )

            # Semicircular SVG Radial Gauge (Layout C centerpiece)
            render_html(
                build_semicircular_gauge_html(
                    prob_pct=live_score["probability_pct"],
                    is_flagged=live_score["is_flagged"],
                    threshold=decision_threshold,
                    actual_label=actual_holdout_label,
                )
            )

            # Behavioural Peer Group Card (K-Means)
            c_prof = live_score["cluster_profile"]
            render_html(
                f"""
                <div class="peer-card">
                    <div class="peer-title">Behavioural Peer Group <span style="font-weight:400; font-size:0.73rem; color:#64748B;">(Exploratory K-Means)</span></div>
                    <div class="peer-stats">
                        <span style="color:{c_prof['badge_color']}; font-weight:700;">Cluster {live_score['cluster_id']} ({c_prof['short_name']})</span>
                        &bull; Avg ${c_prof['avg_amount']:.0f} &bull; {c_prof['weighted_fraud_rate_pct']:.2f}% Weighted Fraud
                    </div>
                </div>
                """
            )

            # Key Risk Drivers (5 clean Layout C bars)
            drivers_html_parts = [
                '<div style="font-size:0.84rem; font-weight:700; color:#E2E8F0; margin-bottom:0.55rem;">Key Risk Drivers <span style="font-weight:400; font-size:0.73rem; color:#64748B;">(Log-Odds Impact)</span></div>'
            ]
            for drv in live_score["top_drivers"]:
                c_val = drv["log_odds_contribution"]
                is_risk = c_val >= 0
                tag_txt = "+Risk:" if is_risk else "-Safe:"
                tag_col = "#FBBF24" if is_risk else "#2DD4BF"
                bar_cls = "driver-bar-risk" if is_risk else "driver-bar-safe"
                drivers_html_parts.append(
                    f"""
                    <div class="driver-item">
                        <div class="driver-top">
                            <span style="color:#CBD5E1;"><strong style="color:{tag_col};">{tag_txt}</strong> {drv['feature_label']}</span>
                            <span style="color:{tag_col}; font-weight:700; font-family:monospace;">{c_val:+.2f}</span>
                        </div>
                        <div class="driver-track">
                            <div class="{bar_cls}" style="width:{drv['bar_width_pct']:.1f}%;"></div>
                        </div>
                    </div>
                    """
                )
            render_html("".join(drivers_html_parts))

    # -----------------------------------------------------------------------
    # COLUMN 3: 3. GenAI Executive Briefing
    # -----------------------------------------------------------------------
    with col3:
        with st.container(border=True):
            active_api_key, api_key_source = resolve_gemini_api_key(st.session_state.api_key_override)

            top_c1, top_c2 = st.columns([2.2, 1.0])
            with top_c1:
                render_html(
                    """
                    <div class="wizard-header" style="border-bottom:none; margin-bottom:0.2rem; padding-bottom:0.2rem;">
                        <span class="wizard-circle">3</span>
                        <div class="wizard-title">3. GenAI Executive Briefing</div>
                    </div>
                    """
                )
            with top_c2:
                with st.popover("⚙️ AI Key", use_container_width=True):
                    st.caption(
                        f"Status: **{'Connected (' + api_key_source + ')' if active_api_key else 'Key Required'}**"
                    )
                    st.selectbox(
                        "Gemini Model",
                        options=GEMINI_MODEL_OPTIONS,
                        key="gemini_model_choice_pop",
                        index=GEMINI_MODEL_OPTIONS.index(st.session_state.gemini_model_choice),
                        on_change=lambda: st.session_state.update(
                            gemini_model_choice=st.session_state.gemini_model_choice_pop
                        ),
                    )
                    st.text_input(
                        "Override GEMINI_API_KEY",
                        type="password",
                        value=st.session_state.api_key_override,
                        key="api_key_pop",
                        placeholder="Paste AIza... key",
                        on_change=lambda: st.session_state.update(
                            api_key_override=st.session_state.api_key_pop
                        ),
                    )

            render_html('<div style="border-top:1px solid #23334E; margin-bottom:0.65rem;"></div>')

            # 4 Stacked Quick-Prompt Buttons (Layout C style)
            triggered_quick_prompt: Optional[str] = None
            for idx, (btn_label, full_prompt_text) in enumerate(MANAGER_QUICK_PROMPTS):
                if st.button(
                    btn_label,
                    key=f"qp_btn_{idx}",
                    help=full_prompt_text,
                    use_container_width=True,
                ):
                    triggered_quick_prompt = full_prompt_text

            # Executive Recommendation & Scrollable Chat Feed
            top_drv_1 = live_score["top_drivers"][0]
            top_drv_2 = live_score["top_drivers"][1]
            render_html(
                f"""
                <div class="exec-rec-box">
                    <div class="exec-rec-title">Executive Recommendation &bull; {tx_source_description}</div>
                    <div>&bull; <strong>Triage:</strong> {live_score['action_recommendation']}</div>
                    <div>&bull; <strong>Primary Drivers:</strong> {top_drv_1['feature_label']} (<code>{top_drv_1['log_odds_contribution']:+.2f}</code>) and {top_drv_2['feature_label']} (<code>{top_drv_2['log_odds_contribution']:+.2f}</code>).</div>
                    <div>&bull; <strong>Peer Context:</strong> Exploratory Cluster {live_score['cluster_id']} ({c_prof['weighted_fraud_rate_pct']:.2f}% weighted fraud, avg ${c_prof['avg_amount']:.0f}).</div>
                </div>
                """
            )

            typed_prompt = st.chat_input("Ask AI Advisor a follow-up...")
            incoming_prompt = triggered_quick_prompt or typed_prompt

            chat_box = st.container(height=250, border=False)
            with chat_box:
                if not st.session_state.chat_history and not incoming_prompt:
                    st.caption(
                        "💡 Click any ✨ prompt above or type below for a grounded Gemini analysis "
                        "(locked to IEEE-CIS holdout metrics & Responsible AI guardrails)."
                    )

                for msg in st.session_state.chat_history:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if msg["role"] == "assistant" and msg.get("model_used"):
                            st.caption(f"`{msg['model_used']}` • Grounded")

                if incoming_prompt:
                    st.session_state.chat_history.append({"role": "user", "content": incoming_prompt})
                    with st.chat_message("user"):
                        st.markdown(incoming_prompt)

                    with st.chat_message("assistant"):
                        if not active_api_key:
                            err_reply = (
                                "⚠️ **No `GEMINI_API_KEY` configured.** Click **⚙️ AI Key** at the top-right of this "
                                "card (or set `GEMINI_API_KEY` in Streamlit Secrets) and paste your free Gemini key."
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
                            sel_model = st.session_state.gemini_model_choice
                            with st.spinner(f"Briefing with `{sel_model}`..."):
                                try:
                                    reply_md, actual_model_used = generate_gemini_reply(
                                        api_key=active_api_key,
                                        selected_model=sel_model,
                                        system_prompt=system_instruction,
                                        chat_history=st.session_state.chat_history,
                                    )
                                    st.markdown(reply_md)
                                    st.caption(f"`{actual_model_used}` • Grounded")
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
                                        "If rate-limited (`429`), open **⚙️ AI Key** and switch to `gemini-3.5-flash-lite`."
                                    )
                                    st.error(err_text)
                                    st.session_state.chat_history.append({"role": "assistant", "content": err_text})

            act_c1, act_c2 = st.columns([2.2, 1.0])
            with act_c1:
                transcript_md = format_chat_transcript_markdown(
                    chat_history=st.session_state.chat_history,
                    score_res=live_score,
                    tx_source_desc=tx_source_description,
                    selected_model=st.session_state.gemini_model_choice,
                )
                st.download_button(
                    label="📥 Download .md Report",
                    data=transcript_md.encode("utf-8"),
                    file_name=f"fraud_manager_chat_transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with act_c2:
                if st.button("🗑️ Clear", use_container_width=True):
                    st.session_state.chat_history = []
                    st.rerun()


# ===========================================================================
# TAB 2: HOLDOUT KPIs & RESPONSIBLE AI GOVERNANCE
# ===========================================================================
with tab_gov:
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
            render_html(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """
            )

    st.write("")
    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        st.markdown("#### Holdout Confusion Matrix (`118,108` Test Transactions @ `0.50`)")
        render_html(
            """
            <div class="cm-grid">
                <div class="cm-cell cm-tn">
                    <div class="kpi-label">True Negatives (TN) • Approved Genuine</div>
                    <div class="kpi-value">71,987</div>
                    <div class="kpi-sub">63.1% of genuine customers pass frictionlessly</div>
                </div>
                <div class="cm-cell cm-fp">
                    <div class="kpi-label">False Positives (FP) • False Alarms</div>
                    <div class="kpi-value" style="color:#FCD34D;">42,057</div>
                    <div class="kpi-sub">93.0% of the 45,221 flagged alerts are genuine buyers</div>
                </div>
                <div class="cm-cell cm-fn">
                    <div class="kpi-label">False Negatives (FN) • Missed Frauds</div>
                    <div class="kpi-value" style="color:#FB7185;">900</div>
                    <div class="kpi-sub">22.1% of actual frauds slip below the 0.50 cutoff</div>
                </div>
                <div class="cm-cell cm-tp">
                    <div class="kpi-label">True Positives (TP) • Caught Frauds</div>
                    <div class="kpi-value" style="color:#2DD4BF;">3,164</div>
                    <div class="kpi-sub">77.9% recall out of 4,064 total holdout frauds</div>
                </div>
            </div>
            <div class="caveat-box" style="margin-top:0.8rem;">
                <strong>Why This Matters for Management:</strong> Auto-declining all <strong>45,221</strong> flagged
                checkouts would block <strong>42,057 legitimate customers</strong>. Model scores must route orders
                to low-friction step-up verification (3DS/OTP) or analyst review—never automatic rejection.
            </div>
            """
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
                marker_color=["#14B8A6", "#22A699", "#3B82F6", "#F59E0B", "#FB923C"],
                text=[f"{v:.1f}%" for v in eda_df["Fraud Rate (%)"][::-1]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_eda.add_vline(
            x=3.5,
            line_dash="dash",
            line_color="#94A3B8",
            annotation_text="3.5% Overall Avg",
            annotation_position="top right",
            annotation_font_color="#E2E8F0",
        )
        fig_eda.update_layout(
            xaxis=dict(
                title="Observed Fraud Rate (%)",
                range=[0, 14.2],
                gridcolor="#1F304A",
                tickfont=dict(color="#94A3B8"),
                title_font=dict(color="#94A3B8"),
            ),
            yaxis=dict(title="", tickfont=dict(color="#F1F5F9", size=12)),
            height=305,
            margin=dict(l=10, r=28, t=22, b=34),
            paper_bgcolor="#152033",
            plot_bgcolor="#152033",
            font=dict(color="#F1F5F9"),
        )
        st.plotly_chart(fig_eda, use_container_width=True)

    st.divider()
    st.markdown("### 🧭 Exploratory Unsupervised Clustering: K-Means (`k = 3`)")
    st.caption("Grouped on 6 standardized numeric behavioural signals: `['TransactionAmt', 'C1', 'C2', 'C13', 'D1', 'D15']`.")

    c0, c1, c2 = st.columns(3)
    for col_card, cid in zip([c0, c1, c2], [0, 1, 2]):
        cp = KMEANS_CLUSTER_PROFILES[cid]
        with col_card:
            render_html(
                f"""
                <div class="kpi-card" style="border-top:3px solid {cp['badge_color']};">
                    <div class="kpi-label">Cluster {cid} &bull; {cp['share_pct']} of Dataset</div>
                    <div style="font-size:1.05rem; font-weight:700; color:#F8FAFC; margin-bottom:0.45rem;">{cp['short_name']}</div>
                    <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#CBD5E1; margin-bottom:0.35rem;">
                        <span><strong>Txns:</strong> {cp['transactions']:,}</span>
                        <span><strong>Frauds:</strong> {cp['frauds']:,}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#CBD5E1; margin-bottom:0.45rem;">
                        <span><strong>Weighted Fraud:</strong> <span style="color:{cp['badge_color']}; font-weight:700;">{cp['weighted_fraud_rate_pct']:.2f}%</span></span>
                        <span><strong>Avg Basket:</strong> ${cp['avg_amount']:.2f}</span>
                    </div>
                    <div class="kpi-sub">{cp['summary']}</div>
                </div>
                """
            )

    render_html(
        """
        <div class="caveat-box" style="margin-top:0.85rem;">
            <strong>Crucial Methodological Caveat:</strong> K-Means clustering is <strong>strictly exploratory</strong>.
            It surfaces natural transaction regimes (such as small-basket high-velocity Cluster 1 vs. mature-tenure Cluster 2)
            and <strong>does NOT classify or predict fraud</strong>.
        </div>
        """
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
            render_html(
                f"""
                <div class="kpi-card">
                    <div style="font-weight:700; font-size:0.95rem; margin-bottom:0.35rem; color:#2DD4BF;">{r_title}</div>
                    <div class="kpi-sub" style="font-size:0.84rem; color:#CBD5E1;">{r_body}</div>
                </div>
                """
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
            render_html(
                f"""
                <div class="rai-card" style="margin-bottom:0.85rem;">
                    <div style="font-size:0.98rem; font-weight:700; color:#F8FAFC; margin-bottom:0.45rem;">{p_title}</div>
                    <div style="font-size:0.82rem; color:#CBD5E1; margin-bottom:0.45rem; line-height:1.45;">
                        <strong style="color:#FB7185;">Risk:</strong> {p_risk}
                    </div>
                    <div style="font-size:0.82rem; color:#CBD5E1; line-height:1.45;">
                        <strong style="color:#2DD4BF;">Safeguard:</strong> {p_guard}
                    </div>
                </div>
                """
            )
