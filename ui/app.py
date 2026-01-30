import streamlit as st
import requests
import re

BASE_URL = "http://127.0.0.1:8000/api"

st.set_page_config(page_title="Fitness AI — Home", layout="centered")

# -------------------------
# SESSION INITIALIZATION
# -------------------------
if "auth" not in st.session_state:
    st.session_state.auth = False
if "user_id" not in st.session_state:
    st.session_state.user_id = None
if "username" not in st.session_state:
    st.session_state.username = None
if "mode" not in st.session_state:
    st.session_state.mode = "login"    # login / register


# -------------------------
# EMAIL VALIDATOR
# -------------------------
def is_valid_email(email):
    return re.match(r"[^@]+@[^@]+\.[^@]+", email)


# -------------------------
# BACKEND POST
# -------------------------
def api_post(path, payload):
    try:
        res = requests.post(BASE_URL + path, json=payload, timeout=6)
        return res.json(), res.status_code
    except Exception as e:
        return {"error": str(e)}, 500


# -------------------------
# LOGIN PAGE
# -------------------------
def login_page():
    st.title("🔐 Login")

    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if not is_valid_email(email):
            st.error("Invalid email format")
            return

        resp, code = api_post("/auth/login/", {
            "email": email,
            "password": password
        })

        if code == 200 and resp.get("status") == "ok":
            st.session_state.auth = True
            st.session_state.user_id = resp["user_id"]
            st.session_state.username = resp["username"]
            st.success("Login successful!")
            st.switch_page("pages/1_dashboard.py")
        else:
            st.error(resp.get("error", "Invalid credentials"))

    st.write("Don't have an account?")
    if st.button("Register →"):
        st.session_state.mode = "register"
        st.rerun()


# -------------------------
# REGISTER PAGE
# -------------------------
def register_page():
    st.title("📝 Register")

    username = st.text_input("Username")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Create Account"):
        if not username or not is_valid_email(email) or not password:
            st.error("All fields are required and must be valid.")
            return

        resp, code = api_post("/auth/register/", {
            "username": username,
            "email": email,
            "password": password
        })

        if code == 201:
            st.success("Account created. Please login now.")
            st.session_state.mode = "login"
            st.rerun()
        else:
            st.error(resp.get("error", "Registration failed"))

    if st.button("← Back to Login"):
        st.session_state.mode = "login"
        st.rerun()


# -------------------------
# RENDER CORRECT PAGE
# -------------------------
if st.session_state.auth:
    st.switch_page("pages/1_dashboard.py")
else:
    if st.session_state.mode == "login":
        login_page()
    else:
        register_page()
