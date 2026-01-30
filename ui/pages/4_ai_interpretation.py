# ui/pages/4_ai_interpretation.py

import streamlit as st
from shared import api_get, sidebar_menu, require_login

st.set_page_config(page_title="AI Interpretation", layout="wide")

require_login()
sidebar_menu()

st.title("🤖 AI Interpretation of Your InBody Report")

# ------------------------------------
# 1. GET LATEST REPORT FROM BACKEND
# ------------------------------------
user_id = st.session_state.user_id
resp, code = api_get(f"/inbody/latest/{user_id}/")

if code != 200:
    st.error("❌ No InBody report found. Upload one first.")
    st.stop()

data = resp.get("data", {})

st.subheader("📄 Extracted InBody Values")
st.json(data)

# ------------------------------------
# 2. AI INTERPRETATION LOGIC
# ------------------------------------
def analyze_value(name, value, normal_min=None, normal_max=None):
    """Simple helper to classify health zones"""
    if value is None:
        return f"⚠️ {name}: Missing"

    if normal_min is None:
        return f"{name}: {value}"

    if value < normal_min:
        return f"🔻 {name} is LOW ({value}) — needs improvement."
    elif value > normal_max:
        return f"🔺 {name} is HIGH ({value}) — caution advised."
    return f"✅ {name} is Normal ({value})."

# Extract individual values safely
weight      = data.get("weight")
smm         = data.get("smm")
pbf         = data.get("pbf")
bmi         = data.get("bmi")
visceral    = data.get("visceral_fat")
tbw         = data.get("tbw")
protein     = data.get("protein")
minerals    = data.get("minerals")
fat_mass    = data.get("body_fat_mass")


# ------------------------------------
# 3. AI COMMENTARY
# ------------------------------------

def generate_ai_comment(data):
    comments = []

    # BMI
    if bmi:
        if bmi < 18.5:
            comments.append("You are underweight. Increase caloric intake and focus on resistance training.")
        elif bmi < 24.9:
            comments.append("Your BMI is healthy — keep maintaining your current routine.")
        else:
            comments.append("Your BMI is high. Incorporate more cardio + reduce calorie density.")

    # PBF
    if pbf:
        if pbf > 30:
            comments.append("Body fat % is elevated. Focus on calorie deficit and low-GI foods.")
        elif pbf < 15:
            comments.append("Body fat % is low — maintain balanced nutrition.")
        else:
            comments.append("Body fat % is normal.")

    # SMM
    if smm:
        if smm < 25:
            comments.append("SMM is below average — add strength training (compound lifts).")
        elif smm > 35:
            comments.append("Great muscle mass! Keep progressive overload.")
        else:
            comments.append("Muscle mass is in a healthy range.")

    # Visceral Fat
    if visceral:
        if visceral >= 12:
            comments.append("High visceral fat — increase fiber, reduce sugar, do moderate-intensity cardio.")
        elif visceral <= 5:
            comments.append("Visceral fat is excellent.")
        else:
            comments.append("Visceral fat is normal.")

    if not comments:
        comments.append("No AI insights available.")

    return comments


ai_comments = generate_ai_comment(data)


# ------------------------------------
# 4. DISPLAY INTERPRETATION
# ------------------------------------
st.subheader("🧠 AI Health Interpretation")

for c in ai_comments:
    if "HIGH" in c or "elevated" in c or "High" in c:
        st.error(c)
    elif "LOW" in c or "underweight" in c:
        st.warning(c)
    else:
        st.success(c)


# ------------------------------------
# 5. DISPLAY RISK ZONES
# ------------------------------------
st.subheader("⚠️ Risk Zones")

risk_items = []

if pbf and pbf > 30:
    risk_items.append("High body fat percentage")

if visceral and visceral >= 12:
    risk_items.append("High visceral fat — increased metabolic risk")

if bmi and bmi >= 25:
    risk_items.append("Potential overweight/obese classification")

if fat_mass and fat_mass > 20:
    risk_items.append("High trunk / total body fat mass")

if risk_items:
    for r in risk_items:
        st.error(f"❗ {r}")
else:
    st.success("No major risk indicators.")


# ------------------------------------
# 6. POSITIVE METRICS
# ------------------------------------
st.subheader("💚 Strong Points")

strengths = []

if smm and smm >= 28:
    strengths.append("Good skeletal muscle mass")

if tbw and tbw >= 35:
    strengths.append("Healthy hydration level")

if protein and protein >= 10:
    strengths.append("Good protein balance")

if bmi and 18.5 <= bmi <= 24.9:
    strengths.append("Healthy BMI range")

for s in strengths:
    st.success(f"✔ {s}")

if not strengths:
    st.info("No high-performance measurements detected yet.")
