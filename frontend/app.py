"""
app.py (frontend)
-------------------
This is the ONLY file with a visible UI. Streamlit turns plain Python
into a webpage - no HTML/CSS/JS needed. Every time you interact with
the page (click, type, upload), Streamlit re-runs this whole script
top to bottom with the new input - that's just how Streamlit works,
it's not a bug.

This file does NOT do any AI/RAG work itself. It only:
  1. Shows a file uploader -> sends the PDF to the backend's /upload
  2. Shows a chat box -> sends the question to the backend's /chat
  3. Displays whatever the backend sends back

Run this file with: streamlit run frontend/app.py
"""

import streamlit as st
import requests

# Change this to your deployed backend's URL once you deploy on Render.
# For now, while testing on your own laptop, this points at your own
# machine ("localhost" = "this computer"), port 8000.
BACKEND_URL = "http://localhost:8000"

st.set_page_config(page_title="Enterprise Knowledge Assistant", page_icon="📄")
st.title("📄 Enterprise Knowledge Assistant")
st.caption("Upload a document, then ask questions about it.")

# st.session_state persists data BETWEEN re-runs of the script (since
# Streamlit re-runs the whole file on every interaction). We use it here
# to remember the chat history and whether a document has been uploaded.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_ready" not in st.session_state:
    st.session_state.doc_ready = False

# -----------------------------------------------------------------
# FILE UPLOAD SECTION
# -----------------------------------------------------------------
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file is not None and not st.session_state.doc_ready:
    with st.spinner("Reading and indexing your document..."):
        # requests.post sends the file to our FastAPI backend's /upload
        # endpoint over HTTP - this is the backend and frontend "talking."
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
        response = requests.post(f"{BACKEND_URL}/upload", files=files)

    if response.status_code == 200:
        data = response.json()
        st.success(f"Processed '{data['filename']}' into {data['chunks_created']} chunks. Ask away!")
        st.session_state.doc_ready = True
    else:
        st.error(f"Upload failed: {response.text}")

# -----------------------------------------------------------------
# CHAT SECTION
# -----------------------------------------------------------------
# Re-display the full chat history on every re-run (otherwise it would
# disappear each time you send a new message).
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Ask a question about the uploaded document...")

if question:
    if not st.session_state.doc_ready:
        st.warning("Upload a PDF first before asking questions.")
    else:
        # Show the user's own message immediately.
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        # Call the backend's /chat endpoint, which runs the LangGraph agent.
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = requests.post(f"{BACKEND_URL}/chat", json={"question": question})
                if response.status_code == 200:
                    answer = response.json()["answer"]
                else:
                    answer = f"Error: {response.text}"
                st.write(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
