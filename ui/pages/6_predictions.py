# # ui/pages/6_predictions.py
# import streamlit as st
# import os, joblib, json, math
# import numpy as np
# import matplotlib.pyplot as plt
# from pathlib import Path

# # try import backend engine (path depends on your PYTHONPATH)
# try:
#     from ai_api.supplement_engine import normalized_model_to_safe, compute_protein_target_grams
# except Exception:
#     # If running Streamlit standalone, add project root to sys.path in your environment
#     from importlib import import_module
#     normalized_model_to_safe = None
#     compute_protein_target_grams = None

# ROOT = Path("/mnt/d/fitness_ai_final")  # update if necessary
# MODELS_DIR = ROOT / "models"

# st.set_page_config(page_title="Predictions & SHAP", layout="wide")
# st.title("🔮 Predictions — Supplement Dosage (Model + Safe)")

# # Helper: load model file
# def load_model_file(name):
#     path = MODELS_DIR / name
#     if not path.exists():
#         return None
#     try:
#         return joblib.load(path)
#     except Exception as e:
#         st.warning(f"Could not load model {name}: {e}")
#         return None

# # load models (these names used in your training script)
# MODELS = {
#     "whey": load_model_file("supplement_whey_g_model.pkl"),
#     "creatine": load_model_file("supplement_creatine_g_model.pkl"),
#     "bcaa": load_model_file("supplement_BCAA_g_model.pkl"),
#     "multivitamin_mg": load_model_file("supplement_multivitamin_mg_model.pkl"),
#     "water_l": load_model_file("Water_Intake_Lday_model.pkl"),
# }

# st.sidebar.header("User / Input")
# with st.sidebar.form("input_form"):
#     age = st.number_input("Age", min_value=12, max_value=100, value=28)
#     gender = st.selectbox("Gender", ["male", "female", "other"])
#     height_cm = st.number_input("Height (cm)", min_value=100, max_value=230, value=170)
#     weight_kg = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0)
#     smm_kg = st.number_input("Skeletal Muscle Mass (kg) (optional)", value=0.0)
#     body_fat_pct = st.number_input("Body Fat % (optional)", min_value=0.0, max_value=80.0, value=20.0)
#     goal = st.selectbox("Goal", ["maintenance", "hypertrophy/gain", "cutting/lose fat", "endurance"])
#     activity_level = st.selectbox("Activity level", ["low", "moderate", "high", "very high"])
#     submit_input = st.form_submit_button("Run predictions")

# if not submit_input:
#     st.info("Fill inputs and click Run predictions to generate model outputs.")
#     st.stop()

# # Build feature vector for models (naive approach: create a dict — adjust to match your training features)
# # NOTE: your pipelines expect specific columns/order; check feature_metadata.json to align
# feature_metadata_path = MODELS_DIR / "feature_metadata.json"
# if feature_metadata_path.exists():
#     with open(feature_metadata_path, "r") as f:
#         feature_meta = json.load(f)
#     feature_cols = feature_meta.get("features", [])
# else:
#     # fallback: a minimal set
#     feature_cols = ["Age", "Gender", "Height (cm)", "Weight (kg)", "Body Fat %", "Muscle Mass (kg)"]

# # Create a single-row dataframe-like dict in same keys
# X_row = {}
# for c in feature_cols:
#     if c.lower().startswith("age"):
#         X_row[c] = age
#     elif "gender" in c.lower() or c.lower() == "gender":
#         # training might have encoded gender; we supply raw value and pipeline should handle
#         X_row[c] = 0 if gender == "male" else 1 if gender == "female" else 2
#     elif "height" in c.lower():
#         X_row[c] = height_cm
#     elif "weight" in c.lower():
#         X_row[c] = weight_kg
#     elif "body fat" in c.lower() or "pbf" in c.lower():
#         X_row[c] = body_fat_pct
#     elif "muscle" in c.lower():
#         X_row[c] = smm_kg
#     else:
#         # default guesses
#         X_row[c] = 0

# # Run per-target models (if available), else use simple rule fallback
# raw_preds = {}
# for key, model in MODELS.items():
#     if model is None:
#         # fallback rules
#         if key == "whey":
#             raw_preds[key] = round(max(20.0, weight_kg * 0.3), 2)  # naive: 0.3 g/kg from surveys
#         elif key == "creatine":
#             raw_preds[key] = 5.0
#         elif key == "bcaa":
#             raw_preds[key] = 8.0
#         elif key == "multivitamin_mg":
#             raw_preds[key] = 200.0
#         elif key == "water_l":
#             raw_preds[key] = round(max(2.5, weight_kg * 0.033), 2)
#     else:
#         try:
#             # the model expects DataFrame shape; but many pipelines accept list of dicts or 2D array
#             # We'll attempt both
#             try:
#                 # some pipelines expect pandas DataFrame
#                 import pandas as pd
#                 X_df = pd.DataFrame([X_row])
#                 val = model.predict(X_df)[0]
#             except Exception:
#                 # fallback to numpy array
#                 import numpy as np
#                 arr = np.array([list(X_row.values())], dtype=float)
#                 val = model.predict(arr)[0]
#             raw_preds[key] = float(val)
#         except Exception as e:
#             st.warning(f"Model {key} predict failed: {e}")
#             # fallback
#             if key == "creatine":
#                 raw_preds[key] = 5.0
#             elif key == "water_l":
#                 raw_preds[key] = round(max(2.5, weight_kg * 0.033), 2)
#             else:
#                 raw_preds[key] = 0.0

# # Compose user dict for engine
# user_info = {
#     "weight_kg": weight_kg,
#     "age": age,
#     "gender": gender,
#     "smm_kg": smm_kg if smm_kg > 0 else None,
#     "goal": goal,
#     "activity_level": activity_level
# }

# # Use engine
# try:
#     from ai_api.supplement_engine import normalized_model_to_safe
#     safe_out = normalized_model_to_safe(raw_preds, user_info)
# except Exception as e:
#     st.warning("Supplement engine not available; using simple clamped defaults.")
#     # simple clamp fallback
#     def simple_clamp_all(raw):
#         return {
#             "raw": raw,
#             "clamped": {k: max(0.0, float(v)) for k, v in raw.items()},
#             "protein_target": {"min_g": 0, "max_g": 0, "recommended_g": 0},
#             "final_recommendation": {
#                 "whey_g": raw.get("whey", 20.0),
#                 "creatine_g": raw.get("creatine", 5.0),
#                 "bcaa_g": raw.get("bcaa", 8.0),
#                 "multivitamin_mg": raw.get("multivitamin_mg", 200.0),
#                 "water_l": raw.get("water_l", 2.5),
#             }
#         }
#     safe_out = simple_clamp_all(raw_preds)

# # Display results
# st.success("Model predictions computed (raw + safe recommendations)")
# col1, col2, col3, col4 = st.columns(4)
# col1.metric("Whey (raw, g)", f"{safe_out['raw'].get('whey', 0):.2f}", "")
# col2.metric("Creatine (raw, g)", f"{safe_out['raw'].get('creatine', 0):.2f}", "")
# col3.metric("BCAA (raw, g)", f"{safe_out['raw'].get('bcaa', 0):.2f}", "")
# col4.metric("Water (raw, L/day)", f"{safe_out['raw'].get('water_l', 0):.2f}", "")

# st.markdown("### 🔒 Clinically-sanitized final recommendations")
# rcol1, rcol2, rcol3, rcol4 = st.columns(4)
# rcol1.metric("Whey (g/day)", f"{safe_out['final_recommendation']['whey_g']}")
# rcol2.metric("Creatine (g/day)", f"{safe_out['final_recommendation']['creatine_g']}")
# rcol3.metric("BCAA (g/day)", f"{safe_out['final_recommendation']['bcaa_g']}")
# rcol4.metric("Water (L/day)", f"{safe_out['final_recommendation']['water_l']}")

# st.markdown("Protein target (based on weight & goal):")
# st.write(safe_out["protein_target"])

# # Radar chart (supplement mix)
# labels = ["Whey", "Creatine", "BCAA", "Multivitamin (mg)", "Water (L)"]
# vals = [
#     safe_out["final_recommendation"]["whey_g"],
#     safe_out["final_recommendation"]["creatine_g"],
#     safe_out["final_recommendation"]["bcaa_g"],
#     safe_out["final_recommendation"]["multivitamin_mg"] / 100.0,  # scale down for radar visibility
#     safe_out["final_recommendation"]["water_l"] * 10.0  # scale for visibility
# ]

# fig = plt.figure(figsize=(6,6))
# ax = fig.add_subplot(111, polar=True)
# angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
# vals += vals[:1]
# angles += angles[:1]
# ax.plot(angles, vals, 'o-', linewidth=2)
# ax.fill(angles, vals, alpha=0.25)
# ax.set_thetagrids(np.degrees(angles[:-1]), labels)
# ax.set_title("Supplement Radar (scaled units)")
# st.pyplot(fig)

# # show SHAP / importance PNGs if present
# st.markdown("### 🔎 SHAP / Model explanation images (if available)")
# shap_names = {
#     "whey": "supplement_whey_g_summary_plot.png",
#     "creatine": "supplement_creatine_g_summary_plot.png",
#     "bcaa": "supplement_BCAA_g_summary_plot.png",
#     "multivitamin_mg": "supplement_multivitamin_mg_summary_plot.png",
#     "water_l": "Water_Intake_Lday_summary_plot.png"
# }
# cols = st.columns(3)
# i = 0
# for k, fn in shap_names.items():
#     p = MODELS_DIR / fn
#     if p.exists():
#         with cols[i % len(cols)]:
#             st.image(str(p), caption=f"{k} feature importance", use_column_width=True)
#         i += 1

# ui/pages/6_predictions.py
"""
Streamlit page: Supplement & Hydration Predictions (Style 2 - all inside tabs)
- Auto-load InBody (optional)
- Uses local models in /mnt/d/fitness_ai_final/models/
- Produces cleaned results + simple "safe engine" fallback
- Produces PDF download (if reportlab available) else JSON
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os, json, io, math, requests
from pathlib import Path
from datetime import datetime

st.set_page_config(page_title="Supplement & Hydration Predictions", layout="wide")

ROOT = Path("/mnt/d/fitness_ai_final")
MODELS_DIR = ROOT / "models"

# ---------------------------
# Utility helpers
# ---------------------------
def safe_float(v, default=0.0):
    """Robust conversion to float; handles None/"Optional"/"" etc."""
    try:
        if v is None:
            return float(default)
        if isinstance(v, (int, float, np.floating, np.integer)):
            return float(v)
        s = str(v).strip()
        if s == "" or s.lower() in ("none", "nan", "optional", "n/a"):
            return float(default)
        # remove stray non-numeric characters (except . and - and eE)
        import re
        cleaned = re.sub(r"[^\d\-\+eE\.]", "", s)
        if cleaned == "" or cleaned in ("-", "+"):
            return float(default)
        return float(cleaned)
    except Exception:
        return float(default)

def map_gender(g):
    g = str(g).lower()
    if "female" in g or g.startswith("f"):
        return 1
    return 0  # male default

def map_goal(g):
    g = str(g).lower()
    if "fat" in g:
        return 0  # Fat Loss
    if "mus" in g:
        return 2  # Muscle Gain
    return 1  # Maintenance = 1 (default)

def map_workout_type(w):
    w = str(w).lower()
    if "strength" in w:
        return 0
    if "mixed" in w:
        return 1
    return 2  # cardio

def map_intensity(i):
    i = str(i).lower()
    if "low" in i:
        return 0
    if "medium" in i:
        return 1
    return 2

def map_diet(d):
    d = str(d).lower()
    if "veg" in d and "non" not in d:
        return 0
    if "non" in d:
        return 1
    if "vegan" in d:
        return 2
    return 3  # mixed

def load_models():
    """Try to load the named models, return dict with None for missing."""
    names = {
        "whey": "supplement_whey_g_model.pkl",
        "creatine": "supplement_creatine_g_model.pkl",
        "bcaa": "supplement_BCAA_g_model.pkl",
        "multivitamin": "supplement_multivitamin_mg_model.pkl",
        "water": "Water_Intake_Lday_model.pkl"
    }
    out = {}
    for k, fname in names.items():
        p = MODELS_DIR / fname
        if p.exists():
            try:
                out[k] = joblib.load(str(p))
            except Exception:
                out[k] = None
        else:
            out[k] = None
    return out

MODELS = load_models()

# ---------------------------
# Safe engine (fallback)
# ---------------------------
def safe_engine(raw_preds, inputs):
    """
    Combine raw ML predictions with safe clinical clamps.
    - raw_preds: dict w keys in whey, creatine, bcaa, multivitamin, water
    - inputs: dict of input values (weight_kg, age, goal, activity, sessions_per_week, diet)
    Returns dict {"ml": raw_preds, "safe": safe_preds, "protein_targets": {...}, "notes": {...}}
    """
    w = safe_float(inputs.get("weight_kg", 0.0))
    goal = str(inputs.get("goal", "maintenance")).lower()
    sessions = int(safe_float(inputs.get("sessions_per_week", 0)))
    activity = str(inputs.get("activity_level", "")).lower()
    diet = str(inputs.get("diet_type", "")).lower()

    # Protein target: typical ranges (per kg)
    if "mus" in goal:
        p_min = 1.6
        p_max = 2.2
    elif "fat" in goal:
        p_min = 1.2
        p_max = 1.6
    else:  # maintenance
        p_min = 1.2
        p_max = 1.8

    recommended = (p_min + p_max) / 2.0 * max(1.0, w / w if w>0 else 1.0) * w / w  # avoid divide by zero...
    # simpler recommended: weight * midpoint
    recommended_g = round(w * ((p_min + p_max) / 2.0), 1)
    protein_targets = {
        "min_g": round(w * p_min, 1),
        "max_g": round(w * p_max, 1),
        "recommended_g": recommended_g
    }

    # If ML gave something reasonable, trust it but clamp
    def clamp_val(raw, low, high, default):
        try:
            r = safe_float(raw, default)
        except:
            r = default
        return max(low, min(high, r))

    safe_preds = {}
    # Whey: 0 - 200 g/day (practical clamp), prefer ML if within bounds, else estimated from protein gap
    whey_raw = safe_float(raw_preds.get("whey", 0.0))
    # estimate whey = portion of recommended protein (30-50%) depending on meals/diet
    whey_est = round(protein_targets["recommended_g"] * 0.35, 2)
    safe_preds["whey"] = clamp_val(whey_raw if whey_raw>0 else whey_est, 0.0, 200.0, whey_est)

    # Creatine: standard maintenance dose 3-5 g/day; clamp 0-10
    creatine_raw = safe_float(raw_preds.get("creatine", 0.0))
    creatine_default = 3.0 if ("mus" in goal or sessions>=3) else 0.0
    safe_preds["creatine"] = clamp_val(creatine_raw if creatine_raw>0 else creatine_default, 0.0, 10.0, creatine_default)

    # BCAA: optional; 0-20 g/day
    bcaa_raw = safe_float(raw_preds.get("bcaa", 0.0))
    bcaa_default = 0.0
    safe_preds["bcaa"] = clamp_val(bcaa_raw if bcaa_raw>0 else bcaa_default, 0.0, 20.0, bcaa_default)

    # Multivitamin (mg): 0 - 3000 mg
    multi_raw = raw_preds.get("multivitamin", 0.0)
    # allow diet-based heuristics: veg/vegan => recommend 1000mg multivitamin (example)
    if isinstance(multi_raw, str):
        try:
            multi_raw = float(''.join(ch for ch in multi_raw if ch.isdigit() or ch=='.'))
        except:
            multi_raw = 0.0
    multi_default = 1000.0 if ("vegan" in diet or ("veg" in diet and "non" not in diet)) else 0.0
    safe_preds["multivitamin"] = clamp_val(multi_raw if safe_float(multi_raw,0)>0 else multi_default, 0.0, 3000.0, multi_default)

    # Water (L/day): baseline 0.03 L per kg (approx)
    water_raw = safe_float(raw_preds.get("water", 0.0))
    water_est = round(max(1.2, 0.03 * w), 2)  # at least 1.2 L/day
    safe_preds["water"] = clamp_val(water_raw if water_raw>0 else water_est, 0.5, 10.0, water_est)

    notes = {"logic": "safe_engine_clamped"}

    return {"ml": raw_preds, "safe": safe_preds, "protein_targets": protein_targets, "notes": notes}

# ---------------------------
# Prediction runner
# ---------------------------
def run_predictions(inputs):
    """
    Build a single-row DataFrame for model input, try to predict each available model,
    then combine via safe_engine.
    inputs: dict with keys from form (age, gender, height, weight, body_fat, muscle_mass, goal, etc.)
    """
    # Build raw preds by trying to use loaded MODELS
    raw_preds = {"whey": 0.0, "creatine": 0.0, "bcaa": 0.0, "multivitamin": 0.0, "water": 0.0}
    # Build X row similar to training features
    X = {}
    X["Age"] = safe_float(inputs.get("age", 0))
    X["Gender"] = map_gender(inputs.get("gender", "male"))
    X["Height (cm)"] = safe_float(inputs.get("height_cm", 0))
    X["Weight (kg)"] = safe_float(inputs.get("weight_kg", 0))
    X["Body Fat %"] = safe_float(inputs.get("body_fat_pct", np.nan))
    X["Muscle Mass (kg)"] = safe_float(inputs.get("muscle_mass_kg", np.nan))
    X["BMI"] = round(X["Weight (kg)"] / ((X["Height (cm)"]/100.0)**2), 1) if X["Height (cm)"]>0 else 0.0
    X["Workout Type"] = map_workout_type(inputs.get("workout_type","Strength"))
    X["Intensity"] = map_intensity(inputs.get("intensity","Low"))
    X["Duration (minutes per session)"] = safe_float(inputs.get("duration_min", 45))
    X["Frequency (sessions per week)"] = int(safe_float(inputs.get("sessions_per_week",0)))
    X["Diet Type"] = map_diet(inputs.get("diet_type","Non-Veg"))
    X["Meals per day"] = int(safe_float(inputs.get("meals_per_day",3)))
    X["Sleep Hours per night"] = safe_float(inputs.get("sleep_hours",7))
    X["Energy Level (1–5)"] = safe_float(inputs.get("energy_level",3))
    X["Recovery Score"] = safe_float(inputs.get("recovery_score", 0))
    X["Activity Index"] = safe_float(inputs.get("activity_index", 0))
    X["Goal"] = map_goal(inputs.get("goal","Maintenance"))

    # Create DataFrame
    X_df = pd.DataFrame([X])

    # Try each model
    for k, model in MODELS.items():
        if model is None:
            raw_preds[k] = 0.0
            continue
        try:
            # Some pipelines expect columns; others expect numpy arrays - try both
            pred = model.predict(X_df)
            if isinstance(pred, (list, np.ndarray)):
                raw_preds[k] = float(pred[0])
            else:
                raw_preds[k] = float(pred)
        except Exception:
            try:
                # fallback: transform numeric part only
                raw_preds[k] = float(model.predict(X_df.values.reshape(1, -1))[0])
            except Exception:
                raw_preds[k] = 0.0

    # Combine with safe engine
    try:
        combined = safe_engine(raw_preds, {
            "weight_kg": X["Weight (kg)"],
            "age": X["Age"],
            "goal": inputs.get("goal", ""),
            "activity_level": inputs.get("intensity", ""),
            "sessions_per_week": X["Frequency (sessions per week)"],
            "diet_type": inputs.get("diet_type", "")
        })
    except Exception as e:
        # fallback: return minimal safe defaults
        combined = safe_engine({}, {"weight_kg": X["Weight (kg)"], "goal": inputs.get("goal","")})
        combined["notes"]["safe_error"] = str(e)

    return {"inputs": X, "raw": raw_preds, **combined}

# ---------------------------
# PDF helper (optional)
# ---------------------------
def make_pdf_bytes(results, inputs):
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except Exception:
        return None

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    w, h = letter
    y = h - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "Supplement & Hydration Predictions")
    y -= 30
    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Generated: {datetime.now().isoformat()}")
    y -= 25
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Inputs")
    y -= 18
    c.setFont("Helvetica", 10)
    for k, v in inputs.items():
        c.drawString(60, y, f"{k}: {v}")
        y -= 14
        if y < 80:
            c.showPage()
            y = h - 50
    y -= 8
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Results (safe recommendations)")
    y -= 18
    c.setFont("Helvetica", 12)
    safe = results.get("safe", {})
    c.drawString(60, y, f"Whey: {safe.get('whey',0)} g/day")
    y -= 14
    c.drawString(60, y, f"Creatine: {safe.get('creatine',0)} g/day")
    y -= 14
    c.drawString(60, y, f"BCAA: {safe.get('bcaa',0)} g/day")
    y -= 14
    c.drawString(60, y, f"Multivitamin: {safe.get('multivitamin',0)} mg/day")
    y -= 14
    c.drawString(60, y, f"Water: {safe.get('water',0)} L/day")
    c.showPage()
    c.save()
    buf.seek(0)
    return buf.read()

# ---------------------------
# Page UI (Style 2 - all inside tabs)
# ---------------------------

st.title("🔮 Supplement & Hydration Predictions")

# Tabs: User Input, Model status & Results, Predictions, AI Coach
tabs = st.tabs(["User Input", "Model status & Results", "Predictions", "AI Coach"])

# ---------- TAB 1: User Input ----------
with tabs[0]:
    st.header("User / InBody Input")
    st.write("Fill the form below. Optionally enter a User ID to auto-load an InBody report from the backend `/api/inbody/latest/<user_id>/`.")
    with st.form("pred_form", clear_on_submit=False):
        col1, col2, col3, col4 = st.columns([1,1,1,1])
        with col1:
            user_id = st.text_input("Auto-load InBody for user ID (optional)", value=st.session_state.get("auto_user_id",""))
            age = st.number_input("Age", value=float(st.session_state.get("age",30)), min_value=10.0, max_value=100.0, step=1.0)
            gender = st.selectbox("Gender", options=["male","female"], index=0 if st.session_state.get("gender","male")=="male" else 1)
            height_cm = st.number_input("Height (cm)", value=float(st.session_state.get("height_cm",170.0)), min_value=80.0, max_value=230.0, step=1.0)
        with col2:
            weight_kg = st.number_input("Weight (kg)", value=float(st.session_state.get("weight_kg",70.0)), min_value=20.0, max_value=300.0, step=0.1)
            body_fat_pct = st.number_input("Body Fat %", value=float(st.session_state.get("body_fat_pct",15.0)), min_value=0.0, max_value=60.0, step=0.1)
            muscle_mass_kg = st.number_input("Muscle Mass (kg)", value=float(st.session_state.get("muscle_mass_kg",28.0)), min_value=0.0, max_value=200.0, step=0.1)
            meals_per_day = st.number_input("Meals per day", value=int(st.session_state.get("meals_per_day",3)), min_value=1, max_value=10, step=1)
        with col3:
            workout_type = st.selectbox("Workout Type", options=["Strength","Mixed","Cardio"], index=0)
            intensity = st.selectbox("Intensity", options=["Low","Medium","High"], index=0)
            duration_min = st.number_input("Duration (minutes per session)", value=float(st.session_state.get("duration_min",45.0)), min_value=10.0, max_value=300.0, step=5.0)
            sessions_per_week = st.number_input("Sessions per week", value=int(st.session_state.get("sessions_per_week",3)), min_value=0, max_value=21, step=1)
        with col4:
            diet_type = st.selectbox("Diet Type", options=["Veg","Non-Veg","Vegan","Mixed"], index=1)
            sleep_hours = st.number_input("Sleep Hours per night", value=float(st.session_state.get("sleep_hours",7.0)), min_value=0.0, max_value=24.0, step=0.5)
            energy_level = st.slider("Energy Level (1-5)", min_value=1, max_value=5, value=int(st.session_state.get("energy_level",3)))
            goal = st.selectbox("Goal", options=["Fat Loss","Maintenance","Muscle Gain"], index=1)

        run_clicked = st.form_submit_button("Run Predictions")

    # Auto-load InBody if user_id provided and not empty
    if user_id and user_id.strip() != "":
        st.session_state["auto_user_id"] = user_id.strip()
        try:
            res = requests.get(f"http://127.0.0.1:8000/api/inbody/latest/{user_id.strip()}", timeout=4)
            if res.status_code == 200:
                payload = res.json()
                data = payload.get("data", {}) if isinstance(payload, dict) else {}
                st.success("Loaded InBody for user")
                # Map commonly named fields if present
                if isinstance(data, dict):
                    # Try to populate form defaults (store in session for subsequent rerun)
                    if "Height (cm)" in data or "height_cm" in data:
                        st.session_state["height_cm"] = safe_float(data.get("Height (cm)") or data.get("height_cm"))
                    if "Weight (kg)" in data or "weight_kg" in data:
                        st.session_state["weight_kg"] = safe_float(data.get("Weight (kg)") or data.get("weight_kg"))
                    if "Body Fat %" in data or "body_fat_pct" in data:
                        st.session_state["body_fat_pct"] = safe_float(data.get("Body Fat %") or data.get("body_fat_pct"))
                    if "Muscle Mass (kg)" in data or "muscle_mass_kg" in data:
                        st.session_state["muscle_mass_kg"] = safe_float(data.get("Muscle Mass (kg)") or data.get("muscle_mass_kg"))
                    if "Goal" in data:
                        st.session_state["goal"] = data.get("Goal")
                # trigger rerun to populate
                st.experimental_rerun()
            else:
                st.info("No InBody found for that user or server returned an error.")
        except Exception as e:
            st.info("Auto-load failed (server not reachable): " + str(e))

# ---------- TAB 2: Model status & Results ----------
with tabs[1]:
    st.header("Model status & Results")

    # Basic model load status
    model_status_line = "Models loaded: " + ", ".join([f"{k}:✓" if MODEL is not None else f"{k}:✗" for k, MODEL in MODELS.items()])
    st.markdown(model_status_line)

    # Only run if form submitted (or stored last result)
    if run_clicked or st.session_state.get("_last_results"):
        # collect inputs dictionary (use session values updated by form)
        inputs = {
            "age": age,
            "gender": gender,
            "height_cm": height_cm,
            "weight_kg": weight_kg,
            "body_fat_pct": body_fat_pct,
            "muscle_mass_kg": muscle_mass_kg,
            "workout_type": workout_type,
            "intensity": intensity,
            "duration_min": duration_min,
            "sessions_per_week": sessions_per_week,
            "diet_type": diet_type,
            "meals_per_day": meals_per_day,
            "sleep_hours": sleep_hours,
            "energy_level": energy_level,
            "goal": goal
        }

        # Run predictions
        try:
            res = run_predictions(inputs)
            st.session_state["_last_results"] = res
            st.session_state["_last_payload"] = inputs
            st.success("Model predictions computed (raw + safe recommendations)")
        except Exception as e:
            st.error(f"Prediction error: {e}")
            res = st.session_state.get("_last_results", None)
    else:
        res = None

    # Display results neatly
    if res:
        safe = res.get("safe", {})
        # cards in a row
        c1, c2, c3, c4, c5 = st.columns([1,1,1,1,1.2])
        with c1:
            st.subheader("Whey")
            st.markdown(f"<div style='font-size:34px'>{safe.get('whey', 0):.2f} g/day</div>", unsafe_allow_html=True)
        with c2:
            st.subheader("Creatine")
            st.markdown(f"<div style='font-size:34px'>{safe.get('creatine', 0):.2f} g/day</div>", unsafe_allow_html=True)
        with c3:
            st.subheader("BCAA")
            st.markdown(f"<div style='font-size:34px'>{safe.get('bcaa', 0):.2f} g/day</div>", unsafe_allow_html=True)
        with c4:
            st.subheader("Multivitamin")
            st.markdown(f"<div style='font-size:34px'>{safe.get('multivitamin', 0):.0f} mg/day</div>", unsafe_allow_html=True)
        with c5:
            st.subheader("Water")
            st.markdown(f"<div style='font-size:34px'>{safe.get('water', 0):.2f} L/day</div>", unsafe_allow_html=True)

        st.markdown("---")
        # Protein target box (colored)
        pt = res.get("protein_targets", {"min_g":0,"max_g":0,"recommended_g":0})
        box_html = f"""
        <div style="background:#e6f8ed;border-left:6px solid #34a853;padding:14px;border-radius:6px">
          <h3 style="margin:0 0 6px 0;">Protein target</h3>
          <div style="font-size:16px">
            <strong>Minimum:</strong> {pt['min_g']} g/day &nbsp;&nbsp; - &nbsp;&nbsp;
            <strong>Maximum:</strong> {pt['max_g']} g/day &nbsp;&nbsp; - &nbsp;&nbsp;
            <strong>Recommended:</strong> {pt['recommended_g']} g/day
          </div>
        </div>
        """
        st.markdown(box_html, unsafe_allow_html=True)

        # Notes area (brief)
        notes = res.get("notes", {})
        if notes:
            st.info("Notes: " + json.dumps(notes))

        # Save last payload/res for download
        st.session_state["_last_payload_json"] = json.dumps({"inputs": st.session_state.get("_last_payload", {}), "results": res}, indent=2)

        # PDF / JSON download (PDF if reportlab available)
        pdf_bytes = make_pdf_bytes(res, st.session_state.get("_last_payload", {}))
        coldl, coldr = st.columns([1,1])
        with coldl:
            if pdf_bytes:
                st.download_button("Download results (PDF)", data=pdf_bytes, file_name="predictions.pdf", mime="application/pdf")
            else:
                # fallback to JSON download
                st.download_button("Download results (JSON)", data=st.session_state.get("_last_payload_json","{}"), file_name="predictions.json", mime="application/json")
        with coldr:
            st.button("Clear last results", on_click=lambda: st.session_state.pop("_last_results", None))

    else:
        st.info("Run predictions from the User Input tab to populate results.")

# ---------- TAB 3: Predictions (detailed raw + safe) ----------
with tabs[2]:
    st.header("Predictions")
    if st.session_state.get("_last_results"):
        res = st.session_state["_last_results"]
        st.subheader("Raw model outputs")
        st.write(res.get("raw", {}))
        st.subheader("Clinically-sanitized recommendations")
        st.write(res.get("safe", {}))
    else:
        st.write("No predictions yet — run the form in User Input tab.")

# ---------- TAB 4: AI Coach ----------
with tabs[3]:
    st.header("AI Coach")
    st.write("Practical guidance based on the current results:")
    if st.session_state.get("_last_results"):
        res = st.session_state["_last_results"]
        safe = res.get("safe", {})
        pt = res.get("protein_targets", {})
        # Friendly sentences
        st.markdown(f"- Hydration: aim for **{safe.get('water',0):.2f} L/day** (estimate based on weight & activity).")
        st.markdown(f"- Protein target (total): **{pt.get('recommended_g',0)} g/day** (recommended range {pt.get('min_g',0)}–{pt.get('max_g',0)} g/day).")
        st.markdown(f"- Whey: **{safe.get('whey',0):.2f} g/day** (use whole-food first; supplement to reach total protein if needed).")
        st.markdown(f"- Creatine: **{safe.get('creatine',0):.2f} g/day** (standard: 3–5 g/day for strength; avoid if kidney issues).")
        if safe.get("bcaa",0) > 0:
            st.markdown(f"- BCAA: **{safe.get('bcaa',0):.2f} g/day** (optional; usually not necessary if total protein is adequate).")
        else:
            st.markdown(f"- BCAA: not recommended as primary supplement; focus on protein intake.")
        if safe.get("multivitamin",0) > 0:
            st.markdown(f"- Multivitamin: **{int(safe.get('multivitamin',0))} mg/day**, recommended due to dietary pattern.")
        else:
            st.markdown("- Multivitamin: not flagged by model; consider only if diet is restricted.")
        st.markdown("⚠️ This guidance is model-assisted and informational only. If you have health issues or take medication consult a healthcare professional.")
    else:
        st.write("No results yet. Run predictions from the User Input tab.")

# final small footer
st.markdown("---")
st.caption("Notes: Models are used as a reference. The safe engine clamps outputs to practical clinical-like bounds. This page intentionally hides SHAP and other debug output for a clean user experience.")