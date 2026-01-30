import streamlit as st
st.set_page_config(page_title="Register", page_icon="📝")

def main():
    st.title("📝 Register")

    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    confirm = st.text_input("Confirm Password", type="password")

    if st.button("Create Account"):
        if password != confirm:
            st.error("Passwords do not match")
        else:
            # TODO: call Django API to save user
            st.success("Account created!")
            st.switch_page("0_login.py")

    st.markdown("<br>", unsafe_allow_html=True)
    st.page_link("0_login.py", label="Already have an account? Login →")

if __name__ == "__main__":
    main()
