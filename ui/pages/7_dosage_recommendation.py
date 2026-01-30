# 7_dosage_recommendation.py
import streamlit as st
import requests, json, math
import pandas as pd
from pathlib import Path
import shared

st.set_page_config(page_title="Dosage Recommendation", layout="wide")

# ---------- Helpers ----------
ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

def safe_float(x, default=0.0):
    try:
        if x is None:
            return default
        if isinstance(x, str):
            x = x.strip()
            if x == "":
                return default
        return float(x)
    except Exception:
        try:
            return float(str(x).replace(",", ""))
        except Exception:
            return default

# categorical mappings requested by user
GENDER_MAP = {"male": 0, "female": 1}
WORKOUT_MAP = {"Strength": 0, "Mixed": 1, "Cardio": 2}
INTENSITY_MAP = {"Low": 0, "Medium": 1, "High": 2}
DIET_MAP = {"Non-Veg": 0, "Veg": 1, "Vegan": 2, "Mixed": 3}
GOAL_MAP = {"Maintenance": "Maintenance", "Fat Loss": "Fat Loss", "Muscle Gain": "Muscle Gain"}

def build_payload(form):
    p = {}
    p["Age"] = safe_float(form.get("age"))
    p["Gender"] = form.get("gender")
    p["Height (cm)"] = safe_float(form.get("height"))
    p["Weight (kg)"] = safe_float(form.get("weight"))
    p["Body Fat %"] = safe_float(form.get("body_fat"))
    p["Muscle Mass (kg)"] = safe_float(form.get("muscle_mass"))
    p["Workout Type"] = form.get("workout_type")
    p["Intensity"] = form.get("intensity")
    p["Duration (minutes per session)"] = safe_float(form.get("duration"))
    p["Frequency (sessions per week)"] = safe_float(form.get("sessions"))
    p["Diet Type"] = form.get("diet_type")
    p["Meals per day"] = safe_float(form.get("meals"))
    p["Goal"] = form.get("goal")
    return p

def call_predict_api(payload):
    url = shared.DJANGO_API.rstrip("/") + "/predict/"
    try:
        r = requests.post(url, json=payload, timeout=8)
        return r.json(), r.status_code
    except Exception as e:
        return {"error": str(e)}, 500

def clamp_safe_defaults(out_ml, payload):
    """Return a safe recommendations dict (if backend missing). Conservative rules."""
    wght = payload.get("Weight (kg)") or payload.get("Weight (kg)") or 70
    w = safe_float(wght, 70)
    goal = payload.get("Goal", "Maintenance")
    # protein per kg: guidelines
    if goal.lower() == "fat loss":
        rec_per_kg = 2.0
    elif goal.lower() == "muscle gain":
        rec_per_kg = 1.8
    else:
        rec_per_kg = 1.5
    recommended_protein = round(w * rec_per_kg, 1)
    min_g = round(w * 1.2, 1)
    max_g = round(w * 2.2, 1)

    # simple splits: whey = fraction of protein (30%); creatine base 3 g if strength; bcaa 0
    workout = payload.get("Workout Type", "Strength")
    creatine = 3.0 if workout.lower().startswith("strength") else 0.0
    whey = round(recommended_protein * 0.3, 2)
    bcaa = 0.0
    multivitamin = 0.0
    water = round(max(1.5, w * 0.03), 2)  # liters approx 30 mL/kg

    return {
        "ml": out_ml or {},
        "safe": {
            "whey": whey,
            "creatine": creatine,
            "bcaa": bcaa,
            "multivitamin": multivitamin,
            "water": water
        },
        "protein_targets": {"min_g": min_g, "max_g": max_g, "recommended_g": recommended_protein},
        "notes": {"logic": "safe_engine_clamped"}
    }

# ---------- UI ----------
st.title("🔮 Supplement & Hydration Predictions")

# top: form (boxed)
with st.form(key="input_form"):
    with st.container():
        st.markdown("### User / InBody Input")
        cols = st.columns([1,1,1,1])
        age = cols[0].number_input("Age", value=30, min_value=10, max_value=100, step=1)
        weight = cols[1].number_input("Weight (kg)", value=70.0, min_value=30.0, max_value=300.0, step=0.1, format="%.2f")
        workout_type = cols[2].selectbox("Workout Type", ["Strength","Mixed","Cardio"])
        diet_type = cols[3].selectbox("Diet Type", ["Non-Veg","Veg","Vegan","Mixed"])

        cols2 = st.columns([1,1,1,1])
        gender = cols2[0].selectbox("Gender", ["male","female"])
        bodyfat = cols2[1].number_input("Body Fat %", value=15.0, min_value=0.0, max_value=70.0, step=0.1)
        intensity = cols2[2].selectbox("Intensity", ["Low","Medium","High"])
        meals = cols2[3].number_input("Meals per day", value=3, min_value=1, max_value=10, step=1)

        cols3 = st.columns([1,1,1,1])
        height = cols3[0].number_input("Height (cm)", value=170.0, min_value=100.0, max_value=230.0, step=0.1, format="%.2f")
        muscle = cols3[1].number_input("Muscle Mass (kg)", value=28.0, min_value=0.0, max_value=200.0, step=0.1)
        sessions = cols3[2].number_input("Sessions per week", value=4, min_value=0, max_value=21, step=1)
        goal = cols3[3].selectbox("Goal", ["Maintenance","Fat Loss","Muscle Gain"])

        submitted = st.form_submit_button("Run Predictions")

# Build payload
form = {
    "age": age, "gender": gender, "height": height, "weight": weight,
    "body_fat": bodyfat, "muscle_mass": muscle, "workout_type": workout_type,
    "intensity": intensity, "duration": 60.0, "sessions": sessions,
    "diet_type": diet_type, "meals": meals, "goal": goal
}

payload = build_payload(form)

# Staging area for results
if submitted:
    st.session_state["_last_payload"] = payload
    # Try backend
    res, code = call_predict_api(payload)
    if code == 200 and isinstance(res, dict) and ("safe" in res or "ml" in res):
        combined = res
        st.success("Model predictions computed (raw + safe recommendations)")
    else:
        # fallback
        st.warning("Backend safe/ML not available or failed — using conservative safe defaults.")
        combined = clamp_safe_defaults(None, payload)

    st.session_state["_last_results"] = combined

# Show Model status & Results area (always visible, below)
st.markdown("---")
st.header("Model status & Results")
models_loaded_text = []
# quick check of models on disk (best-effort)
for m in ("supplement_whey_g_model.pkl","supplement_creatine_g_model.pkl","supplement_BCAA_g_model.pkl","supplement_multivitamin_mg_model.pkl","Water_Intake_Lday_model.pkl"):
    models_loaded_text.append(f"{m.split('_')[1] if '_' in m else m.split('.')[0]}:✓" if (MODELS_DIR / m).exists() else f"{m.split('_')[1] if '_' in m else m.split('.')[0]}:✗")
st.write("Models loaded: " + ", ".join(models_loaded_text))

# If results exist show them
results = st.session_state.get("_last_results", None)
if results:
    safe = results.get("safe", {})
    ml = results.get("ml", {})
    protein = results.get("protein_targets", {"min_g":0,"max_g":0,"recommended_g":0})
    notes = results.get("notes", {})

    # compact cards row
    cols = st.columns([1,1,1,1,1])
    cols[0].metric("Whey (g/day)", f"{safe.get('whey', 0):.2f} g/day")
    cols[1].metric("Creatine (g/day)", f"{safe.get('creatine', 0):.2f} g/day")
    cols[2].metric("BCAA (g/day)", f"{safe.get('bcaa', 0):.2f} g/day")
    cols[3].metric("Multivitamin", f"{safe.get('multivitamin', 0):.1f} mg/day")
    cols[4].metric("Water (L/day)", f"{safe.get('water', 0):.2f} L/day")

    st.markdown("### Protein target")
    st.markdown(
        f"<div style='background:#f1f8ff;border-radius:8px;padding:12px'>"
        f"<strong>Minimum:</strong> {protein['min_g']:.1f} g/day &nbsp;&nbsp; "
        f"<strong>Maximum:</strong> {protein['max_g']:.1f} g/day &nbsp;&nbsp; "
        f"<strong>Recommended:</strong> {protein['recommended_g']:.1f} g/day"
        f"</div>", unsafe_allow_html=True)

    # Notes box
    if notes:
        st.info("Notes: " + json.dumps(notes))

    # Small printable summary and export
    st.markdown("---")
    col1, col2 = st.columns([1,3])
    with col1:
        btn_json = st.download_button("Download input+results (JSON)",
                                      data=json.dumps({"payload": payload, "results": results}, indent=2),
                                      file_name="predictions_input_results.json",
                                      mime="application/json")
    with col2:
        st.markdown("**Printable summary** — press print in your browser to save as PDF.")

    # small radar optional (scaled)
    try:
        import matplotlib.pyplot as plt
        labels = ["Whey", "Creatine", "BCAA", "Multivitamin", "Water"]
        vals = [safe.get("whey",0), safe.get("creatine",0), safe.get("bcaa",0), safe.get("multivitamin",0), safe.get("water",0)]
        maxv = max(1.0, max(vals))
        scaled = [v/maxv for v in vals]
        # small figure
        fig = plt.figure(figsize=(4,4))
        ax = fig.add_subplot(111, polar=True)
        import numpy as np
        angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
        vals_plot = scaled + scaled[:1]
        angles_plot = angles + angles[:1]
        ax.plot(angles_plot, vals_plot, linewidth=1)
        ax.fill(angles_plot, vals_plot, alpha=0.2)
        ax.set_thetagrids(np.degrees(angles), labels)
        ax.set_ylim(0,1)
        st.pyplot(fig)
    except Exception:
        pass

else:
    st.info("Run the form above to compute predictions.")

st.markdown("<div style='height:60px'></div>", unsafe_allow_html=True)