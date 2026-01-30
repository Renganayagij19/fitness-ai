# import streamlit as st
# import requests
# from shared import DJANGO_API

# st.set_page_config(page_title="Upload InBody", layout="centered")

# # login check
# if "auth" not in st.session_state or not st.session_state.auth:
#     st.error("❌ Please login first.")
#     st.stop()

# st.title("📤 Upload InBody Report")

# uploaded_file = st.file_uploader(
#     "Drag and drop InBody Image/PDF",
#     type=["jpg", "jpeg", "png", "pdf"]
# )

# if uploaded_file and st.button("Process Report"):

#     files = {"file": uploaded_file.getvalue()}
#     data = {"user_id": st.session_state.user_id}

#     response = requests.post(
#         "http://127.0.0.1:8000/api/inbody/upload/",
#         files={"file": uploaded_file},
#         data=data
#     )

# if uploaded_file:
#     st.subheader("Preview")

#     if uploaded_file.type != "application/pdf":
#         st.image(uploaded_file, caption="Preview", use_container_width=True)

#     if st.button("Process Report", key="process_inbody_btn"):
#         try:
#             files = {
#                 "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
#             }
#             data = {"user_id": st.session_state.user_id}

#             res = requests.post(
#                 f"{DJANGO_API}/inbody/upload/",
#                 data=data,
#                 files=files,
#                 timeout=15
#             )

#             if res.status_code == 200:
#                 st.success("✔ InBody processed successfully!")
#                 response = res.json()
#                 st.json(response.get("data"))
#             else:
#                 st.error(res.text)

#         except Exception as e:
#             st.error(f"Error: {e}")




# ui/pages/2_upload_inbody.py
import streamlit as st
import requests
from shared import sidebar_menu

st.set_page_config(page_title="Upload InBody Report", layout="centered")

# Require login
if "auth" not in st.session_state or not st.session_state.auth:
    st.error("❌ Please login first.")
    st.stop()

sidebar_menu()
st.title("📤 Upload InBody Report")

# --------------------------
# 1. File Upload UI
# --------------------------
uploaded_file = st.file_uploader(
    "Upload InBody Image or PDF",
    type=["jpg", "jpeg", "png", "pdf"],
    help="Upload your InBody120 report"
)

if uploaded_file:
    st.success("File uploaded successfully!")

    # Preview image
    if uploaded_file.type.startswith("image"):
        st.image(uploaded_file, caption="Preview", use_container_width=True)

    # Save file locally so we can post it to backend as bytes
    temp_path = f"/tmp/{uploaded_file.name}"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.info("📄 File ready to process.")

    # --------------------------
    # 2. Send to backend
    # --------------------------
    if st.button("Process Report", key="process_btn"):
        st.info("⏳ Processing InBody Report...")

        try:
            with open(temp_path, "rb") as f:
                response = requests.post(
                    "http://127.0.0.1:8000/api/inbody/upload/",
                    data={"user_id": st.session_state.user_id},
                    files={"file": f}
                )
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.stop()

        # --------------------------
        # 3. Handle backend response
        # --------------------------
        try:
            resp_json = response.json()
        except:
            st.error("❌ Backend did not return JSON.")
            st.write(response.text)
            st.stop()

        if response.status_code != 200:
            st.error(f"❌ Error from backend: {resp_json}")
            st.stop()

        st.success("✅ InBody Report Extracted Successfully!")
        st.json(resp_json)

        # Store extracted results for next pages
        st.session_state["last_inbody_extracted"] = resp_json

        if st.button("➡ Go to Extracted Data", key="next_page_btn"):
            st.switch_page("pages/3_extracted_data.py")
