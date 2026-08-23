"""Streamlit dashboard entry point for SIH26186.

AI-Based Predictive Personnel Stress and Welfare Monitoring System
for Uniformed Forces.
"""

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import streamlit as st

API_URL = "http://localhost:5000/api/predict"

st.set_page_config(
    page_title="Personnel Welfare & Stress Monitoring",
    page_icon="🛡️",
    layout="wide",
)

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


def risk_level_for(score):
    if score < 4:
        return "Low"
    if score <= 7:
        return "Medium"
    return "High"


st.title("🛡️ Personnel Welfare & Stress Monitoring")
st.caption(
    "Estimate a personnel member's stress score from work and lifestyle "
    "indicators via the Flask prediction API."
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
    response = requests.post(API_URL, json=payload, timeout=10)
except requests.exceptions.ConnectionError:
    st.error(
        "**Could not reach the Flask API at** `" + API_URL + "`.\n\n"
        "Start it first (from the project root):\n"
        "```bash\n"
        "./venv/Scripts/python.exe -m flask --app backend/app run\n"
        "```\n"
        "Then click Predict again."
    )
    st.stop()

if response.status_code != 200:
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    st.error(f"**API error {response.status_code}**\n\n{detail}")
    st.stop()

result = response.json()
score = result["predicted_stress_score"]
risk = result["risk_level"]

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

    r2 = result.get("model_metadata", {}).get("r2_score")
    model_type = result.get("model_metadata", {}).get("model_type", "unknown model")
    if r2 is not None:
        st.caption(
            f"Model confidence: R² = {r2:.2f} ({model_type}) — based on proxy "
            "training data, pending official dataset."
        )

with right_col:
    st.pyplot(render_gauge(score))

with st.expander("Request payload sent to the API"):
    st.json(payload)
