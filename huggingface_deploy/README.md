---
title: Personnel Welfare Stress Monitoring
emoji: 🎖️
colorFrom: blue
colorTo: red
sdk: streamlit
sdk_version: 1.62.0
app_file: app.py
pinned: false
---

# Personnel Welfare & Stress Monitoring (SIH26186 prototype)

Enter a person's work and lifestyle details — working hours, daily meeting load, sleep, deadline pressure, job role, and more — and the app predicts a **stress score from 1 to 10**, along with a color-coded risk level (Low / Medium / High) and a gauge visualization.

The machine-learning model (Linear Regression, R² ≈ 0.72 on held-out data) runs entirely inside this Space: no external API is called.

> ⚠️ **Prototype notice:** this model was trained on the Kaggle *"Mental Health & Burnout in Tech Workers 2026"* dataset as a **proxy**, built for the Smart India Hackathon project SIH26186. It is pending retraining on the official Ministry of Home Affairs (MHA) personnel-welfare dataset, so predictions should be treated as a demonstration of the pipeline rather than real welfare assessments.
