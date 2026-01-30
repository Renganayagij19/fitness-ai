# ui/pages/9_meal_plan.py
import streamlit as st
import shared

if "auth" not in st.session_state or not st.session_state.auth:
    st.error("❌ Please login first.")
    st.stop()

shared.sidebar_menu()
st.title("🍽 Meal Plan Generator")

if "auth" not in st.session_state or not st.session_state.auth:
    st.warning("Please login first.")
    st.stop()

cal = st.number_input("Daily calorie target", min_value=1000, max_value=5000, value=2000)
protein = st.number_input("Protein target (g/day)", min_value=20, max_value=400, value=120)
meals = st.selectbox("Meals per day", [2,3,4,5], index=2)

if st.button("Generate simple plan"):
    per_meal = int(cal / meals)
    st.write(f"Target per meal ~ {per_meal} kcal")
    st.write("Example meal plan (high-protein approximation):")
    for i in range(meals):
        st.write(f"- Meal {i+1}: {int(protein/meals)} g protein + carbs + veg")
    st.info("You can later call an LLM summarizer to produce specific recipes.")
