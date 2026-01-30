# ai_api/ml_engine.py
"""
Stable prediction wrapper used by Django /api/predict/
Place trained artifacts under <project_root>/models/
Required files (trained by train.py):
 - goal_model.pkl
 - dosage_model.pkl
 - label_encoders.pkl
 - scaler.pkl
 - feature_columns.pkl
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

def load_pickle(name):
    p = MODEL_DIR / name
    if not p.exists():
        raise FileNotFoundError(str(p))
    return pickle.load(open(p, "rb"))

# lazy-load artifacts
_goal_model = None
_dosage_model = None
_label_encoders = None
_scaler = None
_feature_columns = None

def ensure_loaded():
    global _goal_model, _dosage_model, _label_encoders, _scaler, _feature_columns
    if _goal_model is None:
        _goal_model = load_pickle("goal_model.pkl")
    if _dosage_model is None:
        _dosage_model = load_pickle("dosage_model.pkl")
    if _label_encoders is None:
        _label_encoders = load_pickle("label_encoders.pkl")
    if _scaler is None:
        _scaler = load_pickle("scaler.pkl")
    if _feature_columns is None:
        _feature_columns = load_pickle("feature_columns.pkl")
    return _goal_model, _dosage_model, _label_encoders, _scaler, _feature_columns

def parse_height_to_cm(raw):
    if raw is None:
        return np.nan
    try:
        s = str(raw).strip().lower().replace("cm","").replace(" ","")
        v = float(s)
        if 30 < v < 300:
            return float(v)
    except:
        pass
    # simple feet.inches parse
    s = str(raw).lower().replace("ft", ".").replace("'", ".").replace("-", ".")
    parts = s.split(".")
    try:
        if len(parts) >= 2:
            ft = float(parts[0])
            inches = float(parts[1])
            return round((ft*12 + inches)*2.54, 2)
    except:
        pass
    return np.nan

def preprocess_input(data: dict):
    goal_model, dosage_model, label_encoders, scaler, feature_columns = ensure_loaded()
    df = pd.DataFrame([data])
    # normalize some fields
    if "Height (cm)" in df.columns:
        df["height_cm"] = df["Height (cm)"].apply(parse_height_to_cm)
    elif "height_cm" not in df.columns:
        df["height_cm"] = np.nan

    # ensure all feature columns exist
    for c in feature_columns:
        if c not in df.columns:
            df[c] = np.nan

    # numeric conversion where possible
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors="ignore")
        except:
            pass

    # safe label encoding: unseen -> encoder.classes_[0]
    for col, enc in label_encoders.items():
        if col in df.columns:
            df[col] = df[col].astype(str)
            df[col] = df[col].apply(lambda x: x if x in enc.classes_ else enc.classes_[0])
            df[col] = enc.transform(df[col])

    X = df[feature_columns]
    X_scaled = scaler.transform(X)
    return X_scaled

def predict_all(data: dict):
    goal_model, dosage_model, label_encoders, scaler, feature_columns = ensure_loaded()
    X = preprocess_input(data)

    # goal predict
    encoded_goal = int(goal_model.predict(X)[0])
    goal_label = label_encoders["Goal"].inverse_transform([encoded_goal])[0]

    # dosage
    dosage_pred = dosage_model.predict(X)[0]  # expects 4 outputs

    return {
        "predicted_goal_id": encoded_goal,
        "predicted_goal": str(goal_label),
        "recommended_dosage": {
            "creatine_g": float(dosage_pred[0]),
            "whey_g": float(dosage_pred[1]),
            "bcaa_g": float(dosage_pred[2]),
            "multivitamin_mg": float(dosage_pred[3]),
        }
    }
