import streamlit as st
st.set_page_config(page_title="Login", page_icon="🔐")

def main():
    st.title("🔐 Login")

    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        # TODO: Replace with Django API
        if email == "test@gmail.com" and password == "1234":
            st.session_state.auth = True
            st.session_state.username = email.split("@")[0]
            st.success("Login successful!")
            st.switch_page("1_dashboard.py")
        else:
            st.error("Invalid email or password")

    st.markdown("<br>", unsafe_allow_html=True)
    st.page_link("0_register.py", label="New user? Register →")

if __name__ == "__main__":
    main()
