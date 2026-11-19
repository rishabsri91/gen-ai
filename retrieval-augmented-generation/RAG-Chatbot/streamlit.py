import streamlit as st
import requests
import os

API_URL = "http://localhost:8000"  # FastAPI backend URL

st.set_page_config(
    page_title="RAG Chat App (ChromaDB)",
    page_icon="🤖",
    layout="wide",
)

with st.sidebar:
    st.header("System Status")

    if "check_backend" not in st.session_state:
        st.session_state.check_backend = False

    if st.button("Check Backend Status"):
        st.session_state.check_backend = True

    if st.session_state.check_backend:
        try:
            response = requests.get(f"{API_URL}/", timeout=2)
            st.success("✅ Backend is online and ready")
        except Exception:
            st.error("❌ Cannot connect to backend")
            st.info("Make sure it's running with: `uvicorn main:app --reload`")

    st.header("Session Controls")
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.success("Chat history cleared!")

    st.header("Usage Info")
    st.info("""
    **How to use:**
    1. Upload documents in the "Upload Documents" tab
    2. Switch to "Chat" tab and ask questions
    3. The AI will answer based on your documents
    """)

    st.markdown("---")
    st.markdown("Built with Streamlit, FastAPI, and **ChromaDB**")

if "messages" not in st.session_state:
    st.session_state.messages = []

tab1, tab2 = st.tabs(["Chat", "Upload Documents"])

with tab1:
    st.header("Chat with RAG System")

    st.markdown("""
    <style>
    .stChatFloatingInputContainer {
        position: fixed !important;
        bottom: 0 !important;
        background-color: white !important;
        z-index: 999 !important;
        width: 100% !important;
        padding: 10px !important;
    }
    .main .block-container {
        padding-bottom: 80px !important;
    }
    </style>
    """, unsafe_allow_html=True)

    chat_container = st.container()

    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about the documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

        with chat_container:
            with st.chat_message("assistant"):
                message_placeholder = st.empty()

                try:
                    payload = {
                        "messages": [
                            {"role": msg["role"], "content": msg["content"]}
                            for msg in st.session_state.messages
                        ]
                    }

                    with st.spinner("Thinking..."):
                        response = requests.post(
                            f"{API_URL}/chat",
                            json=payload,
                            headers={"Content-Type": "application/json"},
                            timeout=30,
                        )

                        if response.status_code == 200:
                            full_response = response.json().get("data", "No response from the system.")
                        else:
                            full_response = f"Error: {response.text}"

                    message_placeholder.markdown(full_response)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": full_response})

                except requests.exceptions.ConnectionError:
                    error_msg = "Cannot connect to the backend server. Please make sure it's running."
                    message_placeholder.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg})
                except Exception as e:
                    error_msg = f"An error occurred: {str(e)}"
                    message_placeholder.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg})

with tab2:
    st.header("Upload Documents to Knowledge Base")
    st.markdown("Select one or more files to upload to the RAG system's knowledge base.")

    uploaded_files = st.file_uploader(
        "Choose files to upload",
        accept_multiple_files=True,
        type=["txt", "pdf"],
    )

    if uploaded_files and st.button("Upload to Knowledge Base"):
        with st.spinner("Uploading files..."):
            files_to_upload = []

            for uploaded_file in uploaded_files:
                os.makedirs("temp", exist_ok=True)
                temp_file_path = os.path.join("temp", uploaded_file.name)
                with open(temp_file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                files_to_upload.append(
                    ("files", (uploaded_file.name, open(temp_file_path, "rb"), "application/octet-stream"))
                )

            try:
                response = requests.post(f"{API_URL}/upload", files=files_to_upload)

                if response.status_code == 200:
                    st.success(f"✅ {len(uploaded_files)} files uploaded successfully!")
                    st.json(response.json())
                else:
                    st.error(f"❌ Error uploading files: {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to the backend server. Please make sure it's running.")
                st.info("Run `uvicorn main:app --reload` in your terminal to start the backend.")
            except requests.exceptions.Timeout:
                st.error("❌ Request timed out. The server might be processing large files.")
            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")

            finally:
                for file_tuple in files_to_upload:
                    file_tuple[1][1].close()
                for uploaded_file in uploaded_files:
                    temp_file_path = os.path.join("temp", uploaded_file.name)
                    if os.path.exists(temp_file_path):
                        os.remove(temp_file_path)
