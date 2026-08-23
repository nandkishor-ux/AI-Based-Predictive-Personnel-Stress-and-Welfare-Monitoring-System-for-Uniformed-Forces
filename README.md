# SIH26186 – AI-Based Predictive Personnel Stress and Welfare Monitoring System for Uniformed Forces

Smart India Hackathon 2026 project.

## Project Structure

```
sih26186-personnel-welfare/
├── backend/              # Flask API + ML pipeline
│   ├── app/              # Flask application package
│   │   ├── routes/       # API endpoints (blueprints)
│   │   ├── models/       # ML model training/loading code
│   │   └── utils/        # Helpers, preprocessing, config
│   ├── data/
│   │   ├── raw/          # Original, immutable datasets
│   │   └── processed/    # Cleaned / feature-engineered datasets
│   ├── notebooks/        # EDA and experimentation notebooks
│   └── requirements.txt
├── frontend/             # Streamlit dashboard
│   ├── app.py            # Dashboard entry point
│   └── assets/           # Images, styles, static files
└── README.md
```

## Getting Started

```bash
# Activate the virtual environment
venv\Scripts\activate          # Windows PowerShell: venv\Scripts\Activate.ps1

# Install dependencies
pip install -r backend\requirements.txt

# Run the Streamlit dashboard
streamlit run frontend\app.py
```

## Status

Scaffold only — no model logic or routes implemented yet.
