# ui/pages/10_combined_summary.py
import streamlit as st
from shared import sidebar_menu

if "auth" not in st.session_state or not st.session_state.auth:
    st.error("❌ Please login first.")
    st.stop()


load_css()
sidebar_menu()
require_login()

st.title("📘 Combined Summary")
st.write("Summary of latest scan + AI interpretation + recommendations.")
st.write(st.session_state.get("last_ocr", "No recent scan"))
# ui/pages/10_combined_summary.py
import streamlit as st
import shared

shared.sidebar_menu()
st.title("📘 Combined Summary (profile + ML + RAG)")

if "auth" not in st.session_state or not st.session_state.auth:
    st.warning("Please login first.")
    st.stop()

st.write("This page collects profile + latest ML prediction + evidence summary for a printable plan.")

if st.button("Fetch latest ML & SHAP"):
    # This is mainly sample: call /predict with last-saved profile?
    st.info("This feature requires server-side endpoints to fetch saved profile + ML results. Use Predictions page to compute live.")
    shap_img = shared.fetch_shap_global()
    if shap_img:
        st.image(shap_img)
    else:
        st.warning("No global SHAP image available from backend.")
