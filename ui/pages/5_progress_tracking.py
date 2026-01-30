# ui/pages/5_progress_tracking.py
import streamlit as st
import shared
import pandas as pd
import altair as alt

if "auth" not in st.session_state or not st.session_state.auth:
    st.error("❌ Please login first.")
    st.stop()

shared.sidebar_menu()
st.title("📈 Progress Tracking")

if "auth" not in st.session_state or not st.session_state.auth:
    st.warning("Please login first.")
    st.stop()

st.write("This page expects a small history table. If you have InBody history in your backend, fetch it via an endpoint. Otherwise paste CSV.")

csv_text = st.text_area("Paste CSV with columns date,weight,body_fat,muscle_mass (or leave blank for demo)", height=200)
if csv_text:
    try:
        df = pd.read_csv(pd.io.common.StringIO(csv_text), parse_dates=["date"])
    except Exception as e:
        st.error(f"Failed to parse CSV: {e}")
        st.stop()
else:
    # demo data
    import numpy as np, pandas as pd
    dates = pd.date_range(end=pd.Timestamp.today(), periods=6)
    df = pd.DataFrame({
        "date": dates,
        "weight": [70,71,70.5,70,69.5,69],
        "body_fat": [22,21.5,21,20.5,20,19.8],
        "muscle_mass": [30,30.2,30.3,30.5,30.7,31]
    })

st.line_chart(df.set_index("date")[["weight","body_fat","muscle_mass"]])
st.dataframe(df)
