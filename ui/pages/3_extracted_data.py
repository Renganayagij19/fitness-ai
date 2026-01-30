# ui/pages/3_extracted_data.py

import streamlit as st
from shared import api_get, sidebar_menu, require_login

require_login()
sidebar_menu()

st.title("📘 Extracted InBody Data")

user_id = st.session_state.get("user_id")
if not user_id:
    st.error("User not logged in.")
    st.stop()

# ===============================
# FETCH LATEST REPORT
# ===============================
res, code = api_get(f"/inbody/latest/{user_id}/")

if code != 200:
    st.error(f"Could not load report: {res}")
    st.stop()

data = res.get("data", {})
report_id = res.get("report_id")

st.success(f"📄 InBody Report Loaded (ID #{report_id})")

raw_text = data.get("raw_text", "")

with st.expander("📄 Raw Extracted Text"):
    st.text_area("", raw_text, height=400)


# ===============================
# QUICK ACCESS VARIABLES
# ===============================
weight = data.get("weight")
smm = data.get("smm")
pbf = data.get("pbf")
bmi = data.get("bmi")
tbw = data.get("tbw")
protein = data.get("protein")
minerals = data.get("minerals")
body_fat_mass = data.get("body_fat_mass")
visceral = data.get("visceral_fat")

seg_lean = data.get("segmental_lean", {})
seg_fat = data.get("segmental_fat", {})
scores = data.get("scores", {})
research = data.get("research_params", {})


# ===============================
# MODULAR METRIC DISPLAY
# ===============================

def metric_box(title, value):
    color = "#222" if value is None else "#000"
    bg = "#ffebee" if value is None else "#e8f3ff"
    st.markdown(
        f"""
        <div style="padding:15px;border-radius:10px;background:{bg};margin-bottom:10px;">
            <b>{title}</b><br>
            <span style="font-size:28px;color:{color};">
                {value if value is not None else "❌ Not Detected"}
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )


st.header("📊 Key Body Composition Metrics")
col1, col2, col3 = st.columns(3)

with col1: metric_box("Weight (kg)", weight)
with col2: metric_box("SMM (kg)", smm)
with col3: metric_box("Body Fat % (PBF)", pbf)

col4, col5, col6 = st.columns(3)
with col4: metric_box("BMI", bmi)
with col5: metric_box("Visceral Fat Level", visceral)
with col6: metric_box("Total Body Water (L)", tbw)

col7, col8, col9 = st.columns(3)
with col7: metric_box("Protein (kg)", protein)
with col8: metric_box("Minerals (kg)", minerals)
with col9: metric_box("Body Fat Mass (kg)", body_fat_mass)



# ====================================================
# ⭐ LEG vs TRUNK COMPARISON & MUSCLE BALANCE ANALYSIS
# ====================================================
st.header("🦵 Leg vs 🧍 Trunk – Muscle & Fat Comparison")

la = seg_lean.get("left_arm_kg")
ra = seg_lean.get("right_arm_kg")
tr = seg_lean.get("trunk_kg")
ll = seg_lean.get("left_leg_kg")
rl = seg_lean.get("right_leg_kg")

f_trunk = seg_fat.get("trunk_kg")

issues = []

# LEG MUSCLE WEAKNESS
if ll and rl and tr:
    leg_avg = (ll + rl) / 2
    if leg_avg < tr * 0.60:
        issues.append("⚠️ **Leg muscles significantly weaker than trunk (symmetry imbalance)**")

# TRUNK FAT OVERLOAD
if f_trunk and body_fat_mass:
    if f_trunk > body_fat_mass * 0.35:
        issues.append("🔴 **High trunk fat – central obesity risk**")

# ARM vs ARM imbalance
if la and ra:
    diff = abs(la - ra)
    if diff > 0.5:
        issues.append("⚠️ **Left–Right arm muscle imbalance detected**")

# SHOW VALUES
st.subheader("📌 Lean Mass (kg)")
colA, colB, colC = st.columns(3)
colA.metric("Left Arm", la)
colB.metric("Right Arm", ra)
colC.metric("Trunk", tr)

colA2, colB2 = st.columns(2)
colA2.metric("Left Leg", ll)
colB2.metric("Right Leg", rl)

st.subheader("📌 Fat Mass (kg)")
st.metric("Trunk Fat", f_trunk)

# SHOW RISK ANALYSIS
if issues:
    st.error("🚨 **Body Composition Alerts**")
    for i in issues:
        st.write(i)
else:
    st.success("✅ Muscle balance appears normal.")



# ====================================================
# ⭐ INBODY SCORE + RESEARCH PARAMETERS
# ====================================================
st.header("📈 InBody Score & Health Parameters")

score = scores.get("inbody_score")
max_score = scores.get("inbody_score_max")

bmr = research.get("bmr_kcal")
whr = research.get("whr")
ob_deg = research.get("obesity_degree_percent")

colS, colS2 = st.columns(2)
colS.metric("InBody Score", score)
colS2.metric("Max Score", max_score)

colR1, colR2, colR3 = st.columns(3)
colR1.metric("BMR (kcal)", bmr)
colR2.metric("Waist–Hip Ratio", whr)
colR3.metric("Obesity Degree (%)", ob_deg)


# RISK HIGHLIGHTS
st.subheader("🚨 Risk Zone Detection")

risk_msgs = []

# BMI risk
if bmi and bmi > 29:
    risk_msgs.append("🔴 **High BMI – Obesity risk**")

# PBF risk
if pbf and pbf > 30:
    risk_msgs.append("🟠 **High Body Fat % – requires reduction**")

# Visceral fat risk
if visceral and visceral >= 12:
    risk_msgs.append("🔴 **Visceral Fat ≥ 12 – High metabolic risk**")

# WHR risk
if whr and whr > 0.95:
    risk_msgs.append("🟠 **High Waist–Hip Ratio**")

# Obesity degree risk
if ob_deg and ob_deg > 120:
    risk_msgs.append("🔴 **High Obesity Degree**")

if risk_msgs:
    for r in risk_msgs:
        st.write(r)
else:
    st.success("✅ No critical health risks detected.")



# ====================================================
# NEXT STEP
# ====================================================
st.markdown("---")
st.info("➡ Proceed to **AI Interpretation** for insights based on your extracted metrics.")
st.page_link("pages/4_ai_interpretation.py", label="Go to AI Interpretation →")
