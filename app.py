"""
Managerial Fraud Analytics & Risk Explanation Chatbot
IEEE-CIS E-Commerce Fraud Detection — Problem Statement F5: "Which card transactions are fraudulent?"

Built with Streamlit, Scikit-Learn, and Google Gemini API (`google-genai` SDK).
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

KMEANS_CLUSTER_PROFILES: Dict[int, Dict[str, Any]] = {
    0: {
        "name": "Cluster 0 — Mainstream General Volume",
        "transactions": 435772,
        "frauds": 18478,
        "weighted_fraud_rate_pct": 0.88,
        "avg_amount": 142.08,
        "summary": "Largest volume group (73.8% of dataset), moderate basket size ($142.08 avg), baseline weighted fraud rate (0.88%).",
    },
    1: {
        "name": "Cluster 1 — High-Velocity Small-Basket Outlier",
        "transactions": 906,
        "frauds": 109,
        "weighted_fraud_rate_pct": 2.66,
        "avg_amount": 46.35,
        "summary": "Small anomalous cohort (906 txns), elevated C-count activity, smaller basket ($46.35 avg), highest weighted fraud rate (2.66%).",
    },
    2: {
        "name": "Cluster 2 — Established Long-Tenure Segment",
        "transactions": 153862,
        "frauds": 2076,
        "weighted_fraud_rate_pct": 0.27,
        "avg_amount": 115.58,
        "summary": "Longer account history deltas (D1/D15), $115.58 avg basket, lowest weighted fraud rate (0.27%).",
    },
}

MANAGER_QUICK_PROMPTS: List[Tuple[str, str]] = [
    (
        "1. Explain Active Transaction Decision",
        "Explain why this specific transaction was flagged or approved and what our fraud review team should do next.",
    ),
    (
        "2. Precision (7%) vs. Recall (77.9%)",
        "Our precision is only 7% while recall is 77.9%. Explain in plain business terms what this means for customer friction and manual review costs.",
    ),
    (
        "3. Raising Threshold Above 0.50",
        "If we raise the alert threshold above 0.50 to reduce false alarms, what trade-off do we face?",
    ),
    (
        "4. K-Means & Responsible AI Risks",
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
# Page Setup & Charcoal-Teal Modern Fintech UI Theme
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
    /* Executive Charcoal-Teal Fintech Aesthetic */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .fintech-header {
        background: linear-gradient(135deg, #132227 0%, #192E34 100%);
        border: 1px solid #264149;
        border-left: 4px solid #2BB3B1;
        border-radius: 10px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1.1rem;
    }
    .fintech-header h1 {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        color: #ECF4F6;
        letter-spacing: -0.01em;
    }
    .fintech-header p {
        margin: 0;
        font-size: 0.9rem;
        color: #9FB7BF;
    }
    .kpi-card {
        background-color: #162227;
        border: 1px solid #24373F;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8CA6B0;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #ECF4F6;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #7E99A3;
        margin-top: 0.25rem;
    }
    .badge-flagged {
        display: inline-block;
        background-color: rgba(224, 122, 95, 0.18);
        color: #F29E86;
        border: 1px solid rgba(224, 122, 95, 0.55);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }
    .badge-approved {
        display: inline-block;
        background-color: rgba(43, 179, 177, 0.16);
        color: #4AD2CF;
        border: 1px solid rgba(43, 179, 177, 0.5);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }
    .badge-real {
        display: inline-block;
        background-color: rgba(43, 179, 177, 0.14);
        color: #63D6D4;
        border: 1px solid #26595B;
        padding: 0.15rem 0.55rem;
        border-radius: 6px;
        font-size: 0.73rem;
        font-weight: 500;
    }
    .caveat-box {
        background-color: rgba(43, 179, 177, 0.08);
        border: 1px solid #254B50;
        border-left: 3px solid #2BB3B1;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.86rem;
        color: #C9DCE2;
        margin: 0.6rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Artifact & Data Loaders (with Graceful Dummy Fallback)
# ---------------------------------------------------------------------------
def _ensure_artifacts_exist() -> bool:
    """
    Ensure `.joblib` and sample CSV artifacts exist.
    Invokes `create_dummy_artifacts.py` ONLY if required files are missing.
    Returns True if dummy fallback artifacts are active, False if real artifacts are loaded.
    """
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

    # Extract exact training medians from the fitted SimpleImputer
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
    _ = is_fallback_flag  # ties cache invalidation to fallback state
    df = pd.read_csv(SAMPLE_CSV_PATH)
    return df


# ---------------------------------------------------------------------------
# Inference & Linear Feature Attribution Engine
# ---------------------------------------------------------------------------
def _humanize_feature_name(feat_out_name: str, row_series: pd.Series, medians: Dict[str, float]) -> str:
    """Convert ColumnTransformer feature names into clear managerial labels."""
    if feat_out_name.startswith("num__"):
        col = feat_out_name.replace("num__", "", 1)
        raw_val = row_series.get(col, np.nan)
        if pd.isna(raw_val):
            return f"{col} (imputed median={medians.get(col, 0):.1f})"
        if col == "TransactionAmt":
            return f"TransactionAmt (${float(raw_val):,.2f})"
        if col in {"hour_bin", "day_bin", "card1", "card2", "card3", "card5", "addr1"}:
            return f"{col} ({int(float(raw_val))})"
        return f"{col} ({float(raw_val):.1f})"

    if feat_out_name.startswith("cat__"):
        rest = feat_out_name.replace("cat__", "", 1)
        for cat_col in CAT_COLS:
            prefix = f"{cat_col}_"
            if rest.startswith(prefix):
                cat_val = rest[len(prefix):]
                return f"{cat_col} = {cat_val}"
        return rest
    return feat_out_name


def score_single_transaction(
    lr_pipeline: Any,
    km_bundle: Dict[str, Any],
    tx_df: pd.DataFrame,
    threshold: float,
    medians: Dict[str, float],
) -> Dict[str, Any]:
    """
    Run supervised Logistic Regression inference, exact log-odds feature attribution,
    and exploratory K-Means cluster assignment for a 1-row DataFrame.
    """
    X_row = tx_df[ALL_FEATURES]
    prob = float(lr_pipeline.predict_proba(X_row)[0, 1])
    flagged = prob >= threshold

    # Extract exact linear log-odds contributions from preprocessor & LogisticRegression
    prep = lr_pipeline.named_steps["prep"]
    clf = lr_pipeline.named_steps["lr"]
    x_trans = prep.transform(X_row)
    if hasattr(x_trans, "toarray"):
        x_vec = x_trans.toarray().ravel()
    else:
        x_vec = np.asarray(x_trans).ravel()

    coefs = clf.coef_.ravel()
    intercept = float(clf.intercept_[0])
    contributions = x_vec * coefs
    total_log_odds = float(intercept + contributions.sum())
    feature_names = prep.get_feature_names_out()

    # Rank Top 5 features driving this specific transaction's log-odds
    # Focus primarily on active features (non-zero transformed value) sorted by |contribution|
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
                "direction": "Increases Fraud Risk (+)" if c_val >= 0 else "Reduces Fraud Risk (-)",
            }
        )

    # Exploratory K-Means cluster assignment
    km_cols = km_bundle.get("cols", KM_COLS)
    x_km = km_bundle["scaler"].transform(km_bundle["imputer"].transform(tx_df[km_cols]))
    cluster_id = int(km_bundle["kmeans"].predict(x_km)[0])
    cluster_profile = KMEANS_CLUSTER_PROFILES.get(cluster_id, KMEANS_CLUSTER_PROFILES[0])

    return {
        "probability": prob,
        "probability_pct": round(prob * 100.0, 2),
        "threshold": threshold,
        "is_flagged": flagged,
        "decision_label": "FLAGGED FOR REVIEW" if flagged else "APPROVED",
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
Speak in clear, rigorous, executive-ready business language tailored to risk managers, payment operations leads, and academic evaluators.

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
    """Resolve GEMINI_API_KEY from sidebar override -> st.secrets -> environment variable."""
    if sidebar_key_override and sidebar_key_override.strip():
        return sidebar_key_override.strip(), "Sidebar Input"

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key and str(secret_key).strip() and str(secret_key).strip() != "your-google-gemini-api-key-here":
            return str(secret_key).strip(), "st.secrets"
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
    """
    Query Google Gemini via the official `google-genai` SDK.
    Returns (assistant_text, model_used).
    """
    if not GENAI_SDK_AVAILABLE:
        raise RuntimeError(
            "The `google-genai` package is not installed. Run `pip install google-genai`."
        )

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

    # Attempt requested model first; if endpoint returns model-not-found (404), fall back gracefully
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
    """Export clean Markdown transcript suitable for pasting into an academic report."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    drivers_md = "\n".join(
        f"  - `{d['feature_label']}`: **{d['log_odds_contribution']:+.4f}** log-odds ({d['direction']})"
        for d in score_res["top_drivers"]
    )
    lines = [
        "# Managerial Fraud Analytics & GenAI Risk Explanation Transcript",
        "",
        f"- **Project**: IEEE-CIS E-Commerce Fraud Detection (Problem Statement F5)",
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


# ---------------------------------------------------------------------------
# Sidebar — Transaction Scorer, Threshold Simulator & Gemini Settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ Transaction Scorer & Simulator")

    if is_fallback_active:
        st.warning(
            "**Fallback Dummy Artifacts Active:** Real `.joblib` models were not found, so "
            "`create_dummy_artifacts.py` generated synthetic pipelines. Replace with Colab "
            "exports for real holdout scoring.",
            icon="⚠️",
        )
    else:
        st.markdown(
            '<span class="badge-real">✓ Real IEEE-CIS Trained Artifacts Loaded</span>',
            unsafe_allow_html=True,
        )

    input_mode = st.radio(
        "Transaction Input Source",
        options=["Sample Holdout Transaction", "Manual Custom Simulation"],
        index=0,
        help="Choose a real holdout test row from sample_test_transactions.csv or build a custom what-if scenario.",
    )

    actual_holdout_label: Optional[int] = None
    tx_source_description: str = ""

    if input_mode == "Sample Holdout Transaction":
        option_labels: List[str] = []
        for idx, r in sample_df.iterrows():
            tid = int(r["TransactionID"])
            lbl = "FRAUD" if int(r["isFraud"]) == 1 else "Genuine"
            amt_s = f"${float(r['TransactionAmt']):,.2f}"
            pcd = str(r["ProductCD"])
            c4 = str(r["card4"])
            option_labels.append(f"#{tid} | {amt_s} | Prod {pcd} | {c4} [{lbl}]")

        selected_idx = st.selectbox(
            "Select Holdout Test Transaction",
            options=list(range(len(sample_df))),
            format_func=lambda i: option_labels[i],
            index=0,
        )
        selected_row = sample_df.iloc[selected_idx]
        actual_holdout_label = int(selected_row["isFraud"])
        tid_val = int(selected_row["TransactionID"])

        allow_override = st.checkbox(
            "Enable 'What-If' Edits on Selected Sample",
            value=False,
            help="Unchecked scores the exact holdout row (including original missing values). Checked lets you tweak key fields.",
        )

        if not allow_override:
            active_tx_df = sample_df.iloc[[selected_idx]][ALL_FEATURES].copy()
            tx_source_description = f"Holdout Transaction #{tid_val} (Exact Test Record)"
        else:
            base_dict = selected_row[ALL_FEATURES].to_dict()
            c_amt, c_prod = st.columns([3, 2])
            with c_amt:
                base_dict["TransactionAmt"] = st.number_input(
                    "Amount ($)",
                    min_value=0.01,
                    max_value=50000.0,
                    value=float(base_dict["TransactionAmt"]),
                    step=5.0,
                )
            with c_prod:
                cur_p = str(base_dict["ProductCD"]) if pd.notna(base_dict["ProductCD"]) else "W"
                base_dict["ProductCD"] = st.selectbox(
                    "ProductCD",
                    options=PRODUCT_CATEGORIES,
                    index=PRODUCT_CATEGORIES.index(cur_p) if cur_p in PRODUCT_CATEGORIES else 0,
                )
            c_net, c_typ = st.columns(2)
            with c_net:
                cur_c4 = str(base_dict["card4"]) if pd.notna(base_dict["card4"]) else "visa"
                base_dict["card4"] = st.selectbox(
                    "Card Network",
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
                "Hour of Day (hour_bin, 0–23)",
                min_value=0,
                max_value=23,
                value=int(float(base_dict["hour_bin"])),
            )
            active_tx_df = pd.DataFrame([base_dict])[ALL_FEATURES]
            actual_holdout_label = None  # Modified counterfactual
            tx_source_description = f"Modified What-If Simulation (based on Holdout #{tid_val})"

    else:
        c_amt, c_prod = st.columns([3, 2])
        with c_amt:
            m_amt = st.number_input(
                "TransactionAmt ($)",
                min_value=0.01,
                max_value=50000.0,
                value=float(training_medians["TransactionAmt"]),
                step=10.0,
            )
        with c_prod:
            m_prod = st.selectbox("ProductCD", options=PRODUCT_CATEGORIES, index=1)  # default 'C' for easy demo

        c_net, c_typ = st.columns(2)
        with c_net:
            m_card4 = st.selectbox("card4 (Network)", options=CARD4_OPTIONS, index=0)
        with c_typ:
            m_card6 = st.selectbox("card6 (Type)", options=CARD6_OPTIONS, index=1)

        m_email_sel = st.selectbox("P_emaildomain", options=EMAIL_OPTIONS, index=0)
        m_email = np.nan if m_email_sel == "(Missing / Blank)" else m_email_sel

        c_hr, c_day = st.columns(2)
        with c_hr:
            m_hour = st.slider("hour_bin (0–23)", 0, 23, int(training_medians["hour_bin"]))
        with c_day:
            m_day = st.number_input("day_bin", min_value=0, max_value=365, value=int(training_medians["day_bin"]))

        with st.expander("Advanced Features (Card / Distance / Anonymised C & D)"):
            st.caption("Defaults pre-populated with exact training set medians.")
            a1, a2 = st.columns(2)
            with a1:
                m_card1 = st.number_input("card1", 100.0, 25000.0, float(training_medians["card1"]), step=10.0)
                m_card2 = st.number_input("card2", 100.0, 700.0, float(training_medians["card2"]), step=1.0)
                m_card3 = st.number_input("card3 (150=US, 185=Intl)", 100.0, 250.0, float(training_medians["card3"]), step=1.0)
                m_card5 = st.number_input("card5", 100.0, 300.0, float(training_medians["card5"]), step=1.0)
                m_addr1 = st.number_input("addr1", 100.0, 600.0, float(training_medians["addr1"]), step=1.0)
                m_dist1 = st.number_input("dist1", 0.0, 10000.0, float(training_medians["dist1"]), step=5.0)
                m_c1 = st.number_input("C1 (count)", 0.0, 5000.0, float(training_medians["C1"]), step=1.0)
                m_c2 = st.number_input("C2 (count)", 0.0, 5000.0, float(training_medians["C2"]), step=1.0)
            with a2:
                m_c13 = st.number_input("C13 (count)", 0.0, 5000.0, float(training_medians["C13"]), step=1.0)
                m_d1 = st.number_input("D1 (timedelta)", 0.0, 1000.0, float(training_medians["D1"]), step=1.0)
                m_d2 = st.number_input("D2 (timedelta)", 0.0, 1000.0, float(training_medians["D2"]), step=1.0)
                m_d3 = st.number_input("D3 (timedelta)", 0.0, 1000.0, float(training_medians["D3"]), step=1.0)
                m_d4 = st.number_input("D4 (timedelta)", 0.0, 1000.0, float(training_medians["D4"]), step=1.0)
                m_d10 = st.number_input("D10 (timedelta)", 0.0, 1000.0, float(training_medians["D10"]), step=1.0)
                m_d15 = st.number_input("D15 (timedelta)", 0.0, 1000.0, float(training_medians["D15"]), step=1.0)

        manual_record = {
            "TransactionAmt": m_amt,
            "card1": m_card1,
            "card2": m_card2,
            "card3": m_card3,
            "card5": m_card5,
            "addr1": m_addr1,
            "dist1": m_dist1,
            "C1": m_c1,
            "C2": m_c2,
            "C13": m_c13,
            "D1": m_d1,
            "D2": m_d2,
            "D3": m_d3,
            "D4": m_d4,
            "D10": m_d10,
            "D15": m_d15,
            "day_bin": m_day,
            "hour_bin": m_hour,
            "ProductCD": m_prod,
            "card4": m_card4,
            "card6": m_card6,
            "P_emaildomain": m_email,
        }
        active_tx_df = pd.DataFrame([manual_record])[ALL_FEATURES]
        tx_source_description = f"Manual Simulation (${m_amt:,.2f}, Product {m_prod}, {m_card4} {m_card6})"

    st.divider()
    decision_threshold = st.slider(
        "Alert Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="Transactions at or above this probability are routed for fraud review (default holdout benchmark = 0.50).",
    )

    # Run Live Scoring
    live_score = score_single_transaction(
        lr_pipeline=lr_pipeline,
        km_bundle=km_bundle,
        tx_df=active_tx_df,
        threshold=decision_threshold,
        medians=training_medians,
    )

    # Sidebar Live Results Panel
    st.markdown("#### Live Model Output")
    badge_html = (
        '<span class="badge-flagged">⚠️ FLAGGED FOR REVIEW</span>'
        if live_score["is_flagged"]
        else '<span class="badge-approved">✓ APPROVED (BELOW THRESHOLD)</span>'
    )
    st.markdown(badge_html, unsafe_allow_html=True)

    m_col1, m_col2 = st.columns(2)
    m_col1.metric(
        "Fraud Probability",
        f"{live_score['probability_pct']:.1f}%",
        delta=f"{live_score['probability'] - decision_threshold:+.2%} vs thresh",
        delta_color="inverse",
    )
    m_col2.metric(
        "Exploratory Cluster",
        f"Cluster {live_score['cluster_id']}",
        delta=f"{live_score['cluster_profile']['weighted_fraud_rate_pct']:.2f}% w. fraud",
        delta_color="off",
    )

    if actual_holdout_label is not None:
        outcome_map = {
            (1, True): "True Positive (Caught Fraud)",
            (1, False): "False Negative (Missed Fraud)",
            (0, True): "False Positive (False Alarm on Genuine Customer)",
            (0, False): "True Negative (Correctly Approved Genuine)",
        }
        outcome_str = outcome_map[(actual_holdout_label, live_score["is_flagged"])]
        st.caption(f"**Holdout Label:** `{actual_holdout_label}` → _{outcome_str}_")

    st.caption(
        f"**K-Means Profile:** {live_score['cluster_profile']['summary']} "
        "_(Strictly exploratory; does not classify fraud.)_"
    )

    st.markdown("**Top 5 Log-Odds Feature Contributions:**")
    for drv in live_score["top_drivers"]:
        arrow = "🔺" if drv["log_odds_contribution"] >= 0 else "🔹"
        st.markdown(
            f"- {arrow} `{drv['feature_label']}`: **{drv['log_odds_contribution']:+.3f}**"
        )

    st.divider()
    st.markdown("#### 🤖 Gemini GenAI Configuration")
    selected_gemini_model = st.selectbox(
        "Gemini Model",
        options=GEMINI_MODEL_OPTIONS,
        index=0,
        help="Default: gemini-3.8-flash. Switch to gemini-3.5-flash-lite if rate-limited.",
    )
    sidebar_api_key = st.text_input(
        "Gemini API Key (optional override)",
        type="password",
        placeholder="Paste AIza... key for instant evaluation",
        help="Reads st.secrets['GEMINI_API_KEY'] or GEMINI_API_KEY env var automatically if left blank.",
    )
    active_api_key, api_key_source = resolve_gemini_api_key(sidebar_api_key)
    if active_api_key:
        st.caption(f"🔑 API Key active via **{api_key_source}**")
    else:
        st.caption("🔒 No API key detected yet (enter above or in `.streamlit/secrets.toml`).")


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="fintech-header">
        <h1>🛡️ Managerial Fraud Analytics &amp; Risk Explanation Assistant</h1>
        <p>IEEE-CIS E-Commerce Card Fraud Detection (Problem Statement F5) &bull; Logistic Regression Risk Signal + Exploratory K-Means + Grounded Gemini GenAI</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if is_fallback_active:
    st.warning(
        "⚠️ **Fallback Mode Notice:** The application is currently running on synthetic dummy artifacts "
        "generated by `create_dummy_artifacts.py`. Place your real `fraud_lr_pipeline.joblib` and "
        "`fraud_kmeans_bundle.joblib` in the project root and delete `.using_fallback_artifacts` to score real models."
    )

tab_chat, tab_exec = st.tabs(
    [
        "💬 GenAI Manager Assistant (Chat)",
        "📊 Executive Model & Responsible AI Summary",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: GenAI Manager Assistant (Chat)
# ---------------------------------------------------------------------------
with tab_chat:
    # Compact live transaction context banner for clean report screenshots
    s1, s2, s3, s4 = st.columns([1.4, 1.1, 1.1, 1.6])
    with s1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Active Transaction</div>
                <div class="kpi-value" style="font-size:1.02rem;">{tx_source_description}</div>
                <div class="kpi-sub">Amount: ${float(active_tx_df.iloc[0]['TransactionAmt']):,.2f} &bull; ProductCD: {active_tx_df.iloc[0]['ProductCD']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        decision_color = "#F29E86" if live_score["is_flagged"] else "#4AD2CF"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Predicted Fraud Prob</div>
                <div class="kpi-value" style="color:{decision_color};">{live_score['probability_pct']:.2f}%</div>
                <div class="kpi-sub">{live_score['decision_label']} @ {decision_threshold:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Exploratory K-Means</div>
                <div class="kpi-value" style="font-size:1.18rem;">Cluster {live_score['cluster_id']}</div>
                <div class="kpi-sub">{live_score['cluster_profile']['weighted_fraud_rate_pct']:.2f}% weighted fraud rate</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s4:
        top1 = live_score["top_drivers"][0]
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">#1 Linear Log-Odds Driver</div>
                <div class="kpi-value" style="font-size:1.0rem;">{top1['feature_label']}</div>
                <div class="kpi-sub">Contribution: {top1['log_odds_contribution']:+.4f} ({top1['direction']})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("🔍 Inspect Top 5 Linear Feature Contributions & Transaction Fields", expanded=False):
        d_col1, d_col2 = st.columns([3, 2])
        with d_col1:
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
                )
            )
            fig_drv.update_layout(
                title=f"Top 5 Log-Odds Contributions (Intercept = {live_score['intercept']:+.3f}, Total Logit = {live_score['total_log_odds']:+.3f})",
                xaxis_title="Linear Contribution to Fraud Log-Odds (x_scaled * coef)",
                yaxis_title="",
                height=260,
                margin=dict(l=10, r=40, t=40, b=30),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E6EFF2", size=12),
            )
            st.plotly_chart(fig_drv, use_container_width=True)
        with d_col2:
            st.dataframe(
                drivers_df[["feature_label", "log_odds_contribution", "coefficient", "direction"]].rename(
                    columns={
                        "feature_label": "Feature",
                        "log_odds_contribution": "Log-Odds Impact",
                        "coefficient": "LR Coef",
                        "direction": "Effect",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("#### ⚡ Manager Quick-Prompts")
    st.caption("One-click executive prompts grounded in the live sidebar transaction and holdout benchmark metrics:")

    triggered_quick_prompt: Optional[str] = None
    qp_cols = st.columns(2)
    for idx, (btn_title, full_prompt_text) in enumerate(MANAGER_QUICK_PROMPTS):
        with qp_cols[idx % 2]:
            if st.button(
                f"💬 {btn_title}",
                key=f"qp_btn_{idx}",
                help=full_prompt_text,
                use_container_width=True,
            ):
                triggered_quick_prompt = full_prompt_text

    # Action bar: Export Transcript (.md) & Clear Chat
    tb_col1, tb_col2, tb_col3 = st.columns([2.2, 1.3, 1.0])
    with tb_col2:
        transcript_md = format_chat_transcript_markdown(
            chat_history=st.session_state.chat_history,
            score_res=live_score,
            tx_source_desc=tx_source_description,
            selected_model=selected_gemini_model,
        )
        st.download_button(
            label="📥 Export Chat Transcript (.md)",
            data=transcript_md.encode("utf-8"),
            file_name=f"fraud_manager_chat_transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with tb_col3:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    st.divider()

    if not active_api_key:
        st.info(
            "🔑 **Gemini API Key Required for Live Chat:** Enter your `GEMINI_API_KEY` in the **Sidebar** "
            "(under *Gemini GenAI Configuration*), or configure `.streamlit/secrets.toml` / `GEMINI_API_KEY` "
            "environment variable. All ML scoring, threshold simulation, and feature explanations work offline.",
            icon="ℹ️",
        )

    # Chat message stream container + bottom chat input
    chat_container = st.container()
    typed_prompt = st.chat_input(
        "Ask about this transaction's risk drivers, threshold trade-offs, K-Means segments, or Responsible AI..."
    )

    incoming_prompt = triggered_quick_prompt or typed_prompt

    with chat_container:
        if not st.session_state.chat_history and not incoming_prompt:
            with st.chat_message("assistant"):
                st.markdown(
                    "Welcome! I am grounded in our **IEEE-CIS E-Commerce Fraud Detection** pipeline "
                    "(**590,540** transactions, chronological **80/20** split, balanced **Logistic Regression** + "
                    "exploratory **K-Means `k=3`**) and synced live with the transaction currently selected in the sidebar.\n\n"
                    "Click any **Manager Quick-Prompt** above or type a question below to begin."
                )

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("model_used"):
                    st.caption(f"Model: `{msg['model_used']}` • Grounded in IEEE-CIS Holdout & Live Sidebar Context")

        if incoming_prompt:
            st.session_state.chat_history.append({"role": "user", "content": incoming_prompt})
            with st.chat_message("user"):
                st.markdown(incoming_prompt)

            with st.chat_message("assistant"):
                if not active_api_key:
                    err_reply = (
                        "⚠️ **No `GEMINI_API_KEY` configured.** Please paste a valid Google Gemini API key "
                        "into the password box in the left sidebar (or add it to `.streamlit/secrets.toml`) "
                        "and try your prompt again."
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
                    with st.spinner(f"Generating grounded managerial analysis with `{selected_gemini_model}`..."):
                        try:
                            reply_md, actual_model_used = generate_gemini_reply(
                                api_key=active_api_key,
                                selected_model=selected_gemini_model,
                                system_prompt=system_instruction,
                                chat_history=st.session_state.chat_history,
                            )
                            st.markdown(reply_md)
                            st.caption(
                                f"Model: `{actual_model_used}` • Grounded in IEEE-CIS Holdout & Live Sidebar Context"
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
                                "in the sidebar to `gemini-3.5-flash-lite` (or `gemini-2.5-flash-lite`) and retry."
                            )
                            st.error(err_text)
                            st.session_state.chat_history.append({"role": "assistant", "content": err_text})


# ---------------------------------------------------------------------------
# TAB 2: Executive Model & Responsible AI Summary
# ---------------------------------------------------------------------------
with tab_exec:
    st.markdown("### 📌 Holdout Test Performance KPIs (Chronological 80/20 Split @ 0.50 Threshold)")
    st.caption(
        "Dataset: **590,540** total transactions (**569,877** genuine | **20,663** fraud = **3.50%** prevalence) • "
        "Train: **472,432** rows | Holdout Test: **118,108** rows (`TransactionDT` chronological split to prevent temporal leakage)."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    kpi_specs = [
        ("ROC-AUC", "0.779", "Rank-order discrimination across thresholds"),
        ("PR-AUC", "0.135", "~3.9× lift over 3.50% base fraud rate"),
        ("Recall @ 0.50", "77.9%", "Catches 3,164 of 4,064 holdout frauds"),
        ("Precision @ 0.50", "7.0%", "~7 true frauds per 100 flagged alerts"),
        ("F1-Score @ 0.50", "0.128", "Reflects class_weight='balanced' recall focus"),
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
        st.markdown("#### Holdout Confusion Matrix (`n = 118,108` Test Rows, Threshold = `0.50`)")
        cm_df = pd.DataFrame(
            {
                "Predicted: Approved (0)": [
                    "71,987 (True Negatives — Genuine Approved)",
                    "900 (False Negatives — Missed Frauds)",
                    "72,887",
                ],
                "Predicted: Flagged (1)": [
                    "42,057 (False Positives — Genuine Flagged)",
                    "3,164 (True Positives — Caught Frauds)",
                    "45,221",
                ],
                "Total Actual": ["114,044", "4,064", "118,108"],
            },
            index=["Actual: Genuine (0)", "Actual: Fraud (1)", "Total Predicted"],
        )
        st.table(cm_df)
        st.markdown(
            """
            <div class="caveat-box">
                <strong>Operational Takeaway:</strong> At the default <code>0.50</code> balanced threshold, the model
                captures <strong>77.9%</strong> of all fraudulent transactions (<code>3,164 / 4,064</code>), but generates
                <strong>42,057 false alarms</strong> (<strong>93.0%</strong> of the 45,221 flagged alerts are genuine customers).
                Scores must therefore trigger tiered verification or review queues—never automatic customer rejection.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown("#### EDA Insight: Fraud Rate by Product Category (`ProductCD`)")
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
                marker_color=["#2BB3B1", "#389E9D", "#4F8A8B", "#C98A63", "#E07A5F"],
                text=[f"{v:.1f}%" for v in eda_df["Fraud Rate (%)"][::-1]],
                textposition="outside",
            )
        )
        fig_eda.add_vline(
            x=3.5,
            line_dash="dash",
            line_color="#9FB7BF",
            annotation_text="3.5% Dataset Avg",
            annotation_position="top right",
        )
        fig_eda.update_layout(
            xaxis_title="Observed Fraud Rate (%)",
            yaxis_title="",
            xaxis=dict(range=[0, 14]),
            height=290,
            margin=dict(l=10, r=30, t=20, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E6EFF2", size=12),
        )
        st.plotly_chart(fig_eda, use_container_width=True)

    st.divider()
    st.markdown("### 🧭 Exploratory Unsupervised Learning: K-Means Clustering (`k = 3`)")
    st.caption("Fitted on median-imputed, standardized numeric behavioural features: `['TransactionAmt', 'C1', 'C2', 'C13', 'D1', 'D15']`.")

    km_summary_df = pd.DataFrame(
        [
            {
                "Cluster": "Cluster 0",
                "Transactions": "435,772 (73.8%)",
                "Sample Frauds": "18,478",
                "Weighted Fraud Rate": "0.88%",
                "Avg Transaction Amt": "$142.08",
                "Behavioural Interpretation": "Mainstream e-commerce volume with moderate ticket size and baseline risk.",
            },
            {
                "Cluster": "Cluster 1",
                "Transactions": "906 (0.15%)",
                "Sample Frauds": "109",
                "Weighted Fraud Rate": "2.66% (Highest)",
                "Avg Transaction Amt": "$46.35",
                "Behavioural Interpretation": "High-velocity / elevated count-feature anomaly cohort with smaller average basket.",
            },
            {
                "Cluster": "Cluster 2",
                "Transactions": "153,862 (26.1%)",
                "Sample Frauds": "2,076",
                "Weighted Fraud Rate": "0.27% (Lowest)",
                "Avg Transaction Amt": "$115.58",
                "Behavioural Interpretation": "Established customer histories (high D1/D15 time deltas) with lowest fraud concentration.",
            },
        ]
    )
    st.dataframe(km_summary_df, use_container_width=True, hide_index=True)
    st.markdown(
        """
        <div class="caveat-box">
            <strong>Crucial Methodological Caveat:</strong> K-Means clustering is <strong>strictly exploratory</strong>.
            It discovers unsupervised transaction groupings in 6D feature space and <strong>does NOT classify or predict fraud</strong>.
            All supervised alert probabilities come exclusively from the Logistic Regression pipeline.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### 💼 Managerial Business Recommendations")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">1. Decision Triage Policy</div>
                <div style="font-weight:600; margin-bottom:0.35rem; color:#4AD2CF;">Risk-Review Signal, Never Auto-Reject</div>
                <div class="kpi-sub" style="font-size:0.85rem; color:#C4D7DD;">
                    Use Logistic Regression probabilities alongside existing deterministic fraud rules to route high-risk
                    orders for step-up authentication (3DS/OTP) or analyst review—not automatic customer rejection.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">2. Dynamic Threshold Economics</div>
                <div style="font-weight:600; margin-bottom:0.35rem; color:#4AD2CF;">Capacity &amp; Cost-Aligned Tuning</div>
                <div class="kpi-sub" style="font-size:0.85rem; color:#C4D7DD;">
                    Calibrate the operating threshold dynamically against manual review queue capacity, customer
                    insult / false-decline churn cost, and net chargeback loss by product line.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r3:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">3. Lifecycle &amp; Drift Governance</div>
                <div style="font-weight:600; margin-bottom:0.35rem; color:#4AD2CF;">Continuous Drift Monitoring</div>
                <div class="kpi-sub" style="font-size:0.85rem; color:#C4D7DD;">
                    Track rolling precision, recall, PR-AUC, and feature distribution shift across time windows,
                    retraining on recent confirmed chargebacks as adversarial fraud tactics evolve.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### ⚖️ 4-Pillar Responsible AI Matrix")
    rai_df = pd.DataFrame(
        [
            {
                "Responsible AI Pillar": "1. Bias & Customer Friction",
                "Operational Risk in Fraud Detection": (
                    "With 7.0% precision at the 0.50 threshold, 93% of flagged transactions are genuine customers "
                    "(42,057 false positives). Proxy features like issuer region (card3), billing region (addr1), "
                    "email domain, or ProductCD could disproportionately inconvenience legitimate customer segments if auto-declined."
                ),
                "Concrete Implemented Safeguard": (
                    "Mandate human-in-the-loop / low-friction step-up verification (never automated hard declines), "
                    "expose live threshold trade-off controls, and audit false-positive rates across ProductCD and card segments."
                ),
            },
            {
                "Responsible AI Pillar": "2. Privacy & Data Protection",
                "Operational Risk in Fraud Detection": (
                    "Sending raw cardholder PII (PANs, full names, billing street addresses, personal emails, device IPs) "
                    "to an external LLM API violates PCI-DSS and data-minimisation principles."
                ),
                "Concrete Implemented Safeguard": (
                    "Strict PII redaction: pipeline and Gemini prompts only process tokenised/categorical metadata "
                    "(domain-only P_emaildomain, anonymised C/D aggregates), API keys live in unversioned secrets, and system rules forbid requesting PII."
                ),
            },
            {
                "Responsible AI Pillar": "3. Hallucination Control",
                "Operational Risk in Fraud Detection": (
                    "Unconstrained LLMs may fabricate model accuracy figures, invent non-existent causal stories, or "
                    "misstate K-Means clusters as supervised fraud classifiers, misleading risk managers."
                ),
                "Concrete Implemented Safeguard": (
                    "Low-temperature (T=0.2) generation with a strict Ground-Truth System Prompt locking exact holdout metrics, "
                    "live deterministic pipeline outputs, and explicit instructions refusing unverified numbers."
                ),
            },
            {
                "Responsible AI Pillar": "4. Explainability & Feature Opacity",
                "Operational Risk in Fraud Detection": (
                    "Managers and disputed-transaction reviewers need auditable reasons for each alert, yet IEEE-CIS "
                    "counting (C1–C13) and timedelta (D1–D15) variables have masked proprietary definitions."
                ),
                "Concrete Implemented Safeguard": (
                    "Compute exact mathematical log-odds contributions (x_transformed * lr.coef_) directly from the "
                    "Logistic Regression pipeline for every scored transaction while explicitly disclosing C*/D* anonymisation."
                ),
            },
        ]
    )
    st.table(rai_df)
