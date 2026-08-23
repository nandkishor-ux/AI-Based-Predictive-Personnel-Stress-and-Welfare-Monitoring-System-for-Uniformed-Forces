"""Prediction endpoint for the stress-score regression model."""

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Blueprint, jsonify, request

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

bp = Blueprint("predict", __name__)


def _load_artifacts():
    model_path = MODELS_DIR / "final_model.pkl"
    columns_path = MODELS_DIR / "feature_columns.pkl"
    metadata_path = MODELS_DIR / "model_metadata.json"

    for path in (model_path, columns_path, metadata_path):
        if not path.exists():
            raise RuntimeError(f"Required model artifact not found: {path}")

    model = joblib.load(model_path)
    feature_columns = joblib.load(columns_path)
    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    return model, feature_columns, metadata


MODEL, FEATURE_COLUMNS, MODEL_METADATA = _load_artifacts()

NUMERIC_FIELDS = [
    "age",
    "years_experience",
    "years_at_company",
    "salary_usd",
    "work_hours_per_week",
    "meetings_per_day",
    "team_size",
    "sleep_hours_per_night",
    "exercise_days_per_week",
    "vacation_days_taken",
    "therapy_access",
    "uses_therapy",
    "ai_tools_daily",
    "manager_support_score",
    "work_life_balance_score",
    "job_satisfaction_score",
    "social_support_score",
    "deadline_pressure_score",
    "autonomy_score",
    "seeks_mental_health_support",
    "job_change_intention",
]

CATEGORICAL_FIELDS = [
    "gender",
    "country",
    "job_role",
    "seniority_level",
    "company_size",
    "industry",
    "work_mode",
]

REQUIRED_FIELDS = NUMERIC_FIELDS + CATEGORICAL_FIELDS


def _validate_feature_contract():
    covered = set(NUMERIC_FIELDS)
    for col in FEATURE_COLUMNS:
        matched = next((f for f in CATEGORICAL_FIELDS if col.startswith(f + "_")), None)
        if matched is not None:
            covered.add(matched)
        elif col not in covered:
            raise RuntimeError(f"Feature column '{col}' is not produced by any input field")

    for field in CATEGORICAL_FIELDS:
        if not any(col.startswith(field + "_") for col in FEATURE_COLUMNS):
            raise RuntimeError(f"No one-hot columns found for categorical field '{field}'")


_validate_feature_contract()


def _risk_level(score):
    if score < 4:
        return "Low"
    if score <= 7:
        return "Medium"
    return "High"


@bp.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if payload is None or not isinstance(payload, dict):
        return (
            jsonify({"error": "Request body must be a valid JSON object"}),
            400,
        )

    missing = [field for field in REQUIRED_FIELDS if field not in payload]
    if missing:
        return (
            jsonify(
                {
                    "error": "Missing required fields",
                    "missing_fields": sorted(missing),
                }
            ),
            400,
        )

    row = {}
    invalid = []
    for field in NUMERIC_FIELDS:
        value = pd.to_numeric(payload[field], errors="coerce")
        if pd.isna(value):
            invalid.append(field)
        else:
            row[field] = value

    for field in CATEGORICAL_FIELDS:
        row[field] = str(payload[field])

    if invalid:
        return (
            jsonify(
                {
                    "error": "Fields must be numeric",
                    "invalid_fields": sorted(invalid),
                }
            ),
            400,
        )

    try:
        input_df = pd.DataFrame([row])
        encoded_df = pd.get_dummies(input_df, columns=CATEGORICAL_FIELDS, dtype=float)
        aligned_df = encoded_df.reindex(columns=FEATURE_COLUMNS, fill_value=0.0)
        prediction = float(MODEL.predict(aligned_df)[0])
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    score = round(prediction, 2)

    return jsonify(
        {
            "predicted_stress_score": score,
            "risk_level": _risk_level(score),
            "model_metadata": {
                "model_type": MODEL_METADATA.get("model_type"),
                "r2_score": MODEL_METADATA.get("r2_score"),
            },
        }
    )
