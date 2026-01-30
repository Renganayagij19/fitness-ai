# ui/shared.py
import requests
import json
import streamlit as st
from io import BytesIO

# Backend addresses (change if needed)
DJANGO_API = "http://127.0.0.1:8000/api"
RAG_API = "http://127.0.0.1:9000"

# ---------- network helpers ----------
def api_post(path, payload, base=DJANGO_API, timeout=10):
    url = base.rstrip("/") + "/" + path.lstrip("/")
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        try:
            return r.json(), r.status_code
        except Exception:
            return {"error": "Non-json response", "text": r.text}, r.status_code
    except Exception as e:
        return {"error": str(e)}, 500

def api_get(path, base=DJANGO_API, timeout=8, stream=False):
    url = base.rstrip("/") + "/" + path.lstrip("/")
    try:
        r = requests.get(url, timeout=timeout, stream=stream)
        try:
            return r.json(), r.status_code
        except Exception:
            return {"text": r.content}, r.status_code
    except Exception as e:
        return {"error": str(e)}, 500

def rag_search(query, k=3):
    payload = {"query": query, "k": int(k)}
    return api_post("/search", payload, base=RAG_API)

def rag_summary(query, k=3, model="llama3"):
    payload = {"query": query, "k": int(k), "model": model}
    return api_post("/summary", payload, base=RAG_API)

def fetch_shap_global():
    # tries Django shap endpoint
    try:
        r = requests.get(DJANGO_API + "/shap/", timeout=8)
        if r.status_code == 200:
            return r.content
        return None
    except:
        return None

def fetch_shap_local(payload):
    # first try shap/local then shap/compute
    for p in ("/shap/local/", "/shap/compute/"):
        res, code = api_post(p, payload)
        if code == 200 and isinstance(res, dict) and "error" in res:
            # error returned as json
            continue
        # If server returned raw image bytes (non-json), requests gives exception in helper.
        # Use requests directly here for binary response
        try:
            r = requests.post(DJANGO_API + p, json=payload, timeout=15)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                return r.content
        except:
            pass
    return None

# ---------- Streamlit UI helpers ----------
def sidebar_menu():
    if "auth" not in st.session_state or st.session_state.auth is False:
        return  # 🚫 Don't show sidebar before login

    st.sidebar.title("📌 Navigation")
    st.sidebar.info("Project pages")

    st.sidebar.page_link("pages/1_dashboard.py", label="Dashboard", icon="📊")
    st.sidebar.page_link("pages/2_upload_inbody.py", label="Upload InBody", icon="📤")
    st.sidebar.page_link("pages/3_extracted_data.py", label="Extracted Data", icon="🧬")
    st.sidebar.page_link("pages/4_ai_interpretation.py", label="AI Interpretation", icon="🤖")
    st.sidebar.page_link("pages/5_progress_tracking.py", label="Progress Tracking", icon="📈")
    st.sidebar.page_link("pages/6_predictions.py", label="Predictions", icon="🔮")
    st.sidebar.page_link("pages/7_dosage_recommendation.py", label="Dosage", icon="💊")
    st.sidebar.page_link("pages/8_workout_plan.py", label="Workout Plan", icon="🏋️")
    st.sidebar.page_link("pages/9_meal_plan.py", label="Meal Plan", icon="🍽")
    st.sidebar.page_link("pages/10_combined_summary.py", label="Summary", icon="📘")
    st.sidebar.page_link("pages/11_ai_coach.py", label="AI Coach", icon="🤖")

    st.sidebar.write("---")

    st.sidebar.markdown(f"**User:** {st.session_state.get('username')}")

    if st.sidebar.button("Logout"):
        st.session_state.clear()
        st.rerun()

# ------------ login guard ------------
def require_login():
    if "auth" not in st.session_state or not st.session_state.auth:
        st.error("❌ Please login first.")
        st.stop()
