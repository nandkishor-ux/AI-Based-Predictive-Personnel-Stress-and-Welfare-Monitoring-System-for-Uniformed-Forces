# Personnel Stress & Welfare Monitoring System

**Smart India Hackathon 2026 — Problem Statement SIH26186**
*AI-Based Predictive Personnel Stress and Welfare Monitoring System for Uniformed Forces*
Organization: Ministry of Home Affairs

🔗 **Live App:** [j4xmragtmc8dz82ymz4xmf.streamlit.app](https://j4xmragtmc8dz82ymz4xmf.streamlit.app/)
📦 **Repo:** [AI-Based-Predictive-Personnel-Stress-and-Welfare-Monitoring-System-for-Uniformed-Forces](https://github.com/nandkishor-ux/AI-Based-Predictive-Personnel-Stress-and-Welfare-Monitoring-System-for-Uniformed-Forces)

---

## Overview

This project predicts a personnel welfare "stress score" (1–10) from workload and lifestyle indicators — average work hours, meeting load, sleep, deadline pressure, vacation usage, and role/team context — and flags a risk level (Low / Medium / High) so commanders or HR teams can intervene early.

It's built as a **prototype** using a public proxy dataset while the official MHA dataset for SIH26186 has not yet been released. The moment that dataset becomes available, the same pipeline can be retrained on it directly.

## The data story (why this isn't just `.fit()` and done)

The first dataset used ("Employees Stress Level Dataset," Kaggle) looked usable on the surface — clean, no missing values, a labeled target. But testing revealed a problem:

- **Max feature correlation with the target: 0.045** — essentially zero.
- Three different model families (Logistic Regression, Random Forest, XGBoost) all landed within a few points of random-guess accuracy (~20% on 5 balanced classes).
- Collapsing the target into 3 buckets didn't help — Random Forest's "best" result exactly matched the majority-class baseline, meaning it learned nothing.

**Conclusion:** the dataset's labels had no real dependency on its features. No amount of tuning, feature engineering, or fancier models fixes an absence of signal — that's a data problem, not a modeling problem.

So the dataset was replaced with **"Mental Health & Burnout in Tech Workers 2026"** (Kaggle), a synthetic dataset explicitly calibrated against real research (a burnout-index study across 32,644 professionals, NIH and WHO occupational-health sources, and validated clinical instruments PHQ-9/GAD-7). This one held up under the same scrutiny:

- `meetings_per_day` correlated with `stress_score` at **r = 0.61** (confirmed independently, matching the dataset's documentation).
- Other features showed sensible, real correlations: `work_hours_per_week` (0.38), `deadline_pressure_score` (0.32), `sleep_hours_per_night` (−0.23), `vacation_days_taken` (−0.19).

## Modeling process

1. **Leakage removal** — the dataset also contains `burnout_score`, `phq9_score`, `gad7_score`, etc. These are *other measurements of the same underlying construct* as stress, not independent predictors, so they were excluded to avoid data leakage. 71 clean predictive features remained after encoding.

2. **Baseline comparison** — Linear Regression, Random Forest, and XGBoost were trained and compared:

   | Model | R² | RMSE | MAE |
   |---|---|---|---|
   | **Linear Regression** | **0.7205** | 1.1192 | 0.8941 |
   | XGBoost | 0.7177 | 1.1248 | 0.8818 |
   | Random Forest | 0.6967 | 1.1658 | 0.9205 |

3. **Interaction features tested, not assumed** — since Linear Regression narrowly won, interaction terms (e.g. `deadline_pressure_score × work_hours_per_week`) were added to test whether a linear model was missing nonlinear structure. The gain was negligible (R² 0.7205 → 0.7228, ~0.3%), confirming the dataset's relationships are essentially additive. Interaction terms were dropped from the final model.

4. **Final model: Linear Regression.** Chosen over XGBoost despite the near-tie, because:
   - It narrowly leads on R² (variance explained).
   - It's fully explainable — each feature has a direct coefficient, which matters for a welfare-monitoring tool that real people and commanders need to trust and question.
   - It's lighter to deploy, with no extra inference dependencies.

## Architecture

```
Data (Kaggle proxy) → Cleaning & leakage removal → Feature engineering
        → Linear Regression (R²=0.72) → Flask API (local dev)
        → Standalone Streamlit app (deployed)
```

- **`backend/`** — Jupyter notebooks documenting the full investigation (01–09), a Flask REST API (`/api/predict`) for local development/testing, and the saved model artifacts.
- **`frontend/`** — Streamlit dashboard that calls the local Flask API.
- **`huggingface_deploy/`** — a self-contained version of the Streamlit app (model loaded and inference run in-process, no API call) — this is what's deployed live.

## Tech stack

Python · Pandas · scikit-learn · XGBoost · Flask · Streamlit · joblib

## Deployment note

Originally targeted for Hugging Face Spaces, but Hugging Face changed its free-tier policy mid-project (Docker/Gradio Spaces now require a paid plan; the Streamlit SDK option was also deprecated from the Space-creation flow). The app is instead deployed on **Streamlit Community Cloud**, which is purpose-built for Streamlit apps and remains free.

## Limitations & next steps

- **Proxy data.** This model is trained on a general tech-workforce dataset, not military/police personnel. Coefficients and predictions should be read as a working prototype, not a validated tool for uniformed-forces deployment.
- **Pending real dataset.** Once the official MHA dataset for SIH26186 is released, the same cleaning → feature engineering → modeling pipeline can be re-run on it directly.
- **Possible extensions:** batch CSV upload for multi-personnel monitoring, individual prediction explainability (coefficient-weighted contribution breakdown), and role-based access for command-level dashboards.

## Author

Nand Kishor Kumar — B.Tech CSE (AI/ML), IILM University
[GitHub](https://github.com/nandkishor-ux) · [LinkedIn](https://linkedin.com/in/nandkishor)
