"""Standalone Streamlit dashboard for SIH26186 (Hugging Face Spaces deploy).

Loads the trained model directly - no Flask API involved.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

MODELS_DIR = Path(__file__).resolve().parent / "models"

MODEL = joblib.load(MODELS_DIR / "final_model.pkl")
FEATURE_COLUMNS = joblib.load(MODELS_DIR / "feature_columns.pkl")
with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
    MODEL_METADATA = json.load(f)

RISK_COLORS = {"Low": "#2e9e4f", "Medium": "#e8a13c", "High": "#d64545"}

NUMERIC_RANGES = {
    "work_hours_per_week": (35, 72, 47, 1),
    "meetings_per_day": (0.0, 12.0, 4.0, 0.5),
    "sleep_hours_per_night": (3.0, 10.0, 6.0, 0.5),
    "deadline_pressure_score": (1.0, 10.0, 6.4, 0.1),
    "vacation_days_taken": (0, 30, 12, 1),
}

OTHER_NUMERIC_FIELDS = {
    "age": ("Age", 22, 55, 31, 1),
    "years_experience": ("Years of experience", 0, 25, 9, 1),
    "years_at_company": ("Years at company", 0.1, 15.0, 2.5, 0.1),
    "salary_usd": ("Salary (USD)", 40000, 267961, 83000, 1000),
    "team_size": ("Team size", 2, 59, 18, 1),
    "exercise_days_per_week": ("Exercise days per week", 0, 7, 3, 1),
}

BINARY_FIELDS = {
    "therapy_access": "Has access to therapy",
    "uses_therapy": "Currently uses therapy",
    "ai_tools_daily": "Uses AI tools daily",
    "seeks_mental_health_support": "Seeks mental health support",
    "job_change_intention": "Intends to change jobs",
}

SCORE_SCALES = {
    "manager_support_score": "Manager support score",
    "work_life_balance_score": "Work-life balance score",
    "job_satisfaction_score": "Job satisfaction score",
    "social_support_score": "Social support score",
    "autonomy_score": "Autonomy score",
}

CATEGORICAL_FIELDS = [
    "gender",
    "country",
    "job_role",
    "seniority_level",
    "company_size",
    "industry",
    "work_mode",
]

CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male", "Non-binary", "Prefer not to say"],
    "country": ["Australia", "Brazil", "Canada", "France", "Germany",
                "India", "Netherlands", "Singapore", "UK", "USA"],
    "job_role": ["Backend Developer", "Cloud Engineer", "Cybersecurity Engineer",
                 "Data Analyst", "Data Scientist", "DevOps Engineer",
                 "Frontend Developer", "Full Stack Developer", "ML Engineer",
                 "Product Manager", "QA Engineer", "Software Engineer"],
    "seniority_level": ["Junior", "Mid", "Senior", "Lead", "Manager", "Principal"],
    "company_size": ["Startup (1-50)", "Small (51-200)", "Mid (201-1000)",
                     "Large (1001-5000)", "Enterprise (5000+)"],
    "industry": ["AI / ML Startup", "Consulting", "Cybersecurity", "E-commerce",
                 "Enterprise Software", "Fintech", "Gaming", "Healthcare Tech",
                 "SaaS / Cloud", "Social Media / AdTech"],
    "work_mode": ["On-site", "Hybrid", "Remote"],
}


def risk_level_for(score):
    if score < 4:
        return "Low"
    if score <= 7:
        return "Medium"
    return "High"


def predict_stress_score(payload):
    row = {field: float(value) for field, value in payload.items()
           if field not in CATEGORICAL_FIELDS}
    for field in CATEGORICAL_FIELDS:
        row[field] = str(payload[field])

    input_df = pd.DataFrame([row])
    encoded_df = pd.get_dummies(input_df, columns=CATEGORICAL_FIELDS, dtype=float)
    aligned_df = encoded_df.reindex(columns=FEATURE_COLUMNS, fill_value=0.0)

    prediction = float(MODEL.predict(aligned_df)[0])
    return round(prediction, 2)


def render_gauge(score):
    frac = float(np.clip((score - 1) / 9, 0, 1))
    risk = risk_level_for(score)
    color = RISK_COLORS[risk]

    fig, ax = plt.subplots(figsize=(3.6, 2.2), subplot_kw={"aspect": "equal"})
    theta_bg = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta_bg), np.sin(theta_bg), lw=24, color="#e8e8ec",
            solid_capstyle="round")
    if frac > 0:
        theta_val = np.linspace(np.pi, np.pi * (1 - frac), max(int(frac * 200), 2))
        ax.plot(np.cos(theta_val), np.sin(theta_val), lw=24, color=color,
                solid_capstyle="round")

    for tick in range(1, 11):
        angle = np.pi * (1 - (tick - 1) / 9)
        ax.text(1.22 * np.cos(angle), 1.22 * np.sin(angle), str(tick),
                ha="center", va="center", fontsize=9, color="#666666")

    ax.text(0, 0.42, f"{score:.1f}", ha="center", va="center",
            fontsize=30, fontweight="bold", color=color)
    ax.text(0, -0.28, f"risk: {risk}", ha="center", va="center",
            fontsize=11, color="#444444")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-0.55, 1.45)
    ax.axis("off")
    return fig


st.set_page_config(
    page_title="Personnel Welfare & Stress Monitoring",
    page_icon="🎖️",
    layout="wide",
)

st.title("🎖️ Personnel Welfare & Stress Monitoring")
st.caption(
    "Estimate a personnel member's stress score from work and lifestyle "
    "indicators. The trained model runs directly in this app."
)

with st.sidebar:
    st.header("Personnel details")

    with st.form("predict_form"):
        st.subheader("Workload")
        workload = {}
        for field in NUMERIC_RANGES:
            lo, hi, default, step = NUMERIC_RANGES[field]
            label = field.replace("_", " ").capitalize()
            workload[field] = st.slider(label, min_value=lo, max_value=hi,
                                        value=default, step=step)

        st.subheader("Wellbeing & lifestyle")
        lifestyle = {}
        for field, (label, lo, hi, default, step) in OTHER_NUMERIC_FIELDS.items():
            lifestyle[field] = st.slider(label, min_value=lo, max_value=hi,
                                         value=default, step=step)
        toggles = {}
        for field, label in BINARY_FIELDS.items():
            toggles[field] = int(st.toggle(label))

        st.subheader("Support & satisfaction")
        scores = {}
        for field, label in SCORE_SCALES.items():
            scores[field] = st.slider(label, min_value=1.0, max_value=10.0,
                                      value=5.5, step=0.1)

        st.subheader("Demographics & role")
        categoricals = {}
        for field, options in CATEGORICAL_OPTIONS.items():
            categoricals[field] = st.selectbox(field.replace("_", " ").capitalize(),
                                               options)

        submitted = st.form_submit_button("Predict Stress Level", type="primary",
                                          use_container_width=True)

payload = {
    **workload,
    **lifestyle,
    **toggles,
    **scores,
    **categoricals,
}

if not submitted:
    st.info("Fill in the form in the sidebar and click **Predict Stress Level**.")
    st.stop()

try:
    score = predict_stress_score(payload)
except Exception as exc:
    st.error(f"**Prediction failed**\n\n{exc}")
    st.stop()

risk = risk_level_for(score)

left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("Prediction result")
    st.metric(label="Predicted stress score", value=f"{score:.1f} / 10")

    if risk == "Low":
        st.success(f"Risk level: **{risk}** — stress is well controlled.")
    elif risk == "Medium":
        st.warning(f"Risk level: **{risk}** — monitor workload and recovery.")
    else:
        st.error(f"Risk level: **{risk}** — intervention may be warranted.")

    r2 = MODEL_METADATA.get("r2_score")
    if r2 is not None:
        st.caption(
            f"Model confidence: R² = {r2:.2f} ({MODEL_METADATA.get('model_type', 'unknown')}) "
            "— based on proxy training data, pending official dataset."
        )

with right_col:
    st.pyplot(render_gauge(score))

with st.expander("Input used for prediction"):
    st.json(payload)
