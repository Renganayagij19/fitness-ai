# ui/pages/1_dashboard.py
import streamlit as st
import shared

if "auth" not in st.session_state or not st.session_state.auth:
    st.error("❌ Please login first.")
    st.stop()

st.set_page_config(page_title="Dashboard", layout="wide")
shared.sidebar_menu()

if "auth" not in st.session_state or not st.session_state.auth:
    st.warning("Please login from Home page first.")
    st.stop()

st.title("📊 Dashboard")
st.markdown(f"Welcome back, **{st.session_state.username}**")

# Quick summary area
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Latest Predicted Goal", "—")
    st.metric("Last InBody Weight (kg)", "—")
with col2:
    st.metric("Latest Creatine g/day", "—")
    st.metric("Latest Whey g/day", "—")
with col3:
    st.metric("Data points stored", "—")

st.info("Use the left navigation to go to Upload / Interpret / Predictions / RAG pages.")
