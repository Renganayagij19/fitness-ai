# ui/pages/8_workout_plan.py
import streamlit as st
import shared

if "auth" not in st.session_state or not st.session_state.auth:
    st.error("❌ Please login first.")
    st.stop()

shared.sidebar_menu()
st.title("🏋️ Workout Plan Generator")

if "auth" not in st.session_state or not st.session_state.auth:
    st.warning("Please login first.")
    st.stop()

goal = st.selectbox("Main goal", ["Fat Loss","Muscle Gain","Maintenance","Strength"])
days = st.slider("Days per week", 1, 7, 4)
time = st.slider("Minutes per session", 15, 120, 45)

if st.button("Generate plan"):
    # simple rule-based suggestions; you can replace with LLM backend call
    plan = []
    if goal == "Fat Loss":
        plan.append(f"{days} days: mix HIIT (2x/week) + full-body strength {max(1, days-2)}x/week")
    elif goal == "Muscle Gain":
        plan.append(f"{days} days: split routine (push/pull/legs) or upper/lower")
    else:
        plan.append(f"{days} days: balanced combination of strength + cardio")
    plan.append(f"Session time: {time} minutes — warmup + main sets + cool down.")
    st.write("\n".join(plan))
    st.info("For more personalized plans, integrate this page with your LLM or exercise recommender backend.")
