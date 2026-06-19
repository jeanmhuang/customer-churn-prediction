from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="ChurnScope", page_icon="CS", layout="wide")
st.markdown(
    """
    <style>
      .stApp { background: #f3f5f2; color: #17201c; }
      [data-testid="stHeader"] { background: transparent; }
      .block-container { padding-top: 1.5rem; max-width: 1400px; }
      .hero { border-left: 5px solid #e6b94f; padding-left: 18px; margin-bottom: 22px; }
      .hero h1 { font-size: 2.5rem; margin: 0; letter-spacing: 0; }
      .hero p { color: #5f6b63; margin: 5px 0 0; }
      [data-testid="stMetric"] { background: white; border: 1px solid #d5dbd5; padding: 14px; border-radius: 7px; }
      div[data-baseweb="tab-list"] { gap: 6px; }
      div[data-baseweb="tab"] { background: white; border: 1px solid #d5dbd5; border-radius: 6px 6px 0 0; padding: 8px 14px; }
      .risk-high { color: #b54635; font-weight: 800; }
      .risk-low { color: #197451; font-weight: 800; }
    </style>
    <div class="hero"><h1>ChurnScope</h1><p>Customer retention intelligence · IBM Telco churn study</p></div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(ARTIFACTS / "champion.joblib")


@st.cache_data
def load_artifacts():
    metrics = pd.read_csv(ARTIFACTS / "model_metrics.csv")
    sample = pd.read_csv(ARTIFACTS / "evaluation_sample.csv")
    defaults = json.loads((ARTIFACTS / "feature_defaults.json").read_text(encoding="utf-8"))
    shap_path = ARTIFACTS / "shap_importance.csv"
    importance = pd.read_csv(shap_path) if shap_path.exists() else pd.DataFrame()
    return metrics, sample, defaults, importance


required = [ARTIFACTS / "champion.joblib", ARTIFACTS / "model_metrics.csv", ARTIFACTS / "evaluation_sample.csv", ARTIFACTS / "feature_defaults.json"]
if not all(path.exists() for path in required):
    st.error("Model artifacts are missing. Run `python train.py` once, then restart Streamlit.")
    st.stop()

model = load_model()
metrics, sample, defaults, importance = load_artifacts()
champion = metrics.iloc[0]

overview_tab, model_tab, prediction_tab, explain_tab = st.tabs(["Portfolio overview", "Model comparison", "Predict churn", "SHAP explanations"])

with overview_tab:
    cols = st.columns(4)
    cols[0].metric("Customers evaluated", f"{len(sample):,}", "held-out sample")
    cols[1].metric("Observed churn", f"{sample.actual_churn.mean():.1%}")
    cols[2].metric("Champion ROC-AUC", f"{champion.roc_auc:.3f}")
    cols[3].metric("Champion recall", f"{champion.recall:.1%}")
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Risk distribution")
        fig = px.histogram(sample, x="predicted_probability", color="actual_churn", nbins=25, barmode="overlay", labels={"predicted_probability": "Predicted churn probability", "actual_churn": "Actual churn"}, color_discrete_map={0: "#326c91", 1: "#d45c45"})
        fig.update_layout(margin=dict(l=10, r=10, t=15, b=10), legend_title_text="Outcome")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Business framing")
        st.write("ChurnScope ranks customers by retention risk so a customer-success team can focus limited outreach on accounts most likely to leave.")
        st.info("The model supports prioritization, not automatic decisions. Contact cost, offer value, and treatment effectiveness belong in a separate decision layer.")
        st.markdown("**Primary metric:** ROC-AUC measures ranking quality across thresholds. Recall is also reported because missed churners represent lost intervention opportunities.")

with model_tab:
    st.subheader("Three models, one held-out test set")
    display = metrics.copy()
    for column in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]:
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    st.dataframe(display, hide_index=True, use_container_width=True)
    chart = metrics.melt(id_vars="model", value_vars=["roc_auc", "pr_auc", "f1"], var_name="metric", value_name="score")
    fig = px.bar(chart, x="model", y="score", color="metric", barmode="group", range_y=[0, 1], color_discrete_sequence=["#197451", "#326c91", "#e6b94f"])
    fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), legend_title_text="Metric")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The champion is selected by test ROC-AUC. In a production study, hyperparameters would be selected inside cross-validation before touching the test set.")

with prediction_tab:
    st.subheader("Score a customer profile")
    with st.form("prediction-form"):
        a, b, c = st.columns(3)
        tenure = a.slider("Tenure (months)", 0, 72, int(defaults["tenure"]))
        monthly = a.number_input("Monthly charges", 0.0, 150.0, float(defaults["monthly_charges"]), step=1.0)
        total = a.number_input("Total charges", 0.0, 10000.0, float(defaults["total_charges"]), step=25.0)
        contract = b.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=0)
        internet = b.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        payment = b.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        security = c.selectbox("Online security", ["No", "Yes", "No internet service"])
        support = c.selectbox("Tech support", ["No", "Yes", "No internet service"])
        paperless = c.selectbox("Paperless billing", ["Yes", "No"])
        partner = c.selectbox("Partner", ["No", "Yes"])
        dependents = c.selectbox("Dependents", ["No", "Yes"])
        senior = c.checkbox("Senior citizen")
        submitted = st.form_submit_button("Estimate churn risk", type="primary")
    if submitted:
        profile = pd.DataFrame([{
            "senior_citizen": int(senior), "partner": partner, "dependents": dependents, "tenure": tenure,
            "phone_service": "Yes", "internet_service": internet, "online_security": security, "tech_support": support,
            "contract": contract, "paperless_billing": paperless, "payment_method": payment,
            "monthly_charges": monthly, "total_charges": total, "service_count": 4,
            "monthly_to_total_ratio": monthly / total if total else 0,
        }])
        probability = float(model.predict_proba(profile)[0, 1])
        st.metric("Estimated churn probability", f"{probability:.1%}")
        risk_class = "risk-high" if probability >= 0.5 else "risk-low"
        label = "Higher priority for retention review" if probability >= 0.5 else "Lower predicted churn risk"
        st.markdown(f'<p class="{risk_class}">{label}</p>', unsafe_allow_html=True)
        st.caption("This is a portfolio demonstration, not a recommendation to treat or exclude an individual customer.")

with explain_tab:
    st.subheader("XGBoost SHAP importance")
    if importance.empty:
        st.warning("The selected champion is linear, so tree SHAP values were not generated. Model coefficients remain available in the saved pipeline.")
    else:
        top = importance.head(15).sort_values("mean_abs_shap")
        fig = px.bar(top, x="mean_abs_shap", y="feature", orientation="h", color="mean_abs_shap", color_continuous_scale=["#dce8e0", "#197451"], labels={"mean_abs_shap": "Mean |SHAP value|", "feature": "Feature"})
        fig.update_layout(margin=dict(l=10, r=10, t=15, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("SHAP values explain the XGBoost candidate, while the leaderboard may select a different champion. Importance measures contribution magnitude; it does not establish causality or justify different treatment of protected groups.")
