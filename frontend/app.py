
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="Document Intelligence RAG",
    page_icon="📄",
    layout="wide"
)

# Backend API URL
API_URL = "http://127.0.0.1:8000"

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None


# Application title
st.title("📄 Document Intelligence RAG")
st.caption("Upload your PDF and ask questions using AI.")


# Sidebar - PDF Upload
with st.sidebar:
    st.header("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if st.button("Upload and Process", use_container_width=True):

        if uploaded_file is None:
            st.warning("Please select a PDF first.")

        else:
            try:
                with st.spinner("Processing your PDF..."):

                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    }

                    response = requests.post(
                        f"{API_URL}/documents/upload",
                        files=files,
                        timeout=300
                    )

                    response.raise_for_status()
                    result = response.json()

                    st.session_state.uploaded_filename = uploaded_file.name
                    st.session_state.chat_history = []

                st.success("PDF processed successfully!")

                st.write("**Filename:**", result["filename"])
                st.write("**Pages:**", result["total_pages"])
                st.write("**Characters:**", result["total_characters"])
                st.write("**Chunks:**", result["total_chunks"])
                st.write("**Vector Database:**", result["vector_database"])

            except requests.exceptions.RequestException as error:
                st.error(f"Upload failed: {error}")


# Main chat interface
st.header("Chat with your Document")

if st.session_state.uploaded_filename:
    st.success(
        f"Active document: {st.session_state.uploaded_filename}"
    )
else:
    st.info("Upload and process a PDF from the sidebar to get started.")


# Display previous chat messages
for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display source references
        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📚 View Sources"):

                for source in message["sources"]:

                    st.write(f"📄 **{source['filename']}**")
                    st.caption(
                        f"Page: {source['page_number']}"
                    )


# Question input
question = st.chat_input(
    "Ask something about your document..."
)

if question:

    if not st.session_state.uploaded_filename:
        st.warning("Please upload a PDF before asking questions.")

    else:

        # Display user question
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Get AI response
        with st.chat_message("assistant"):

            with st.spinner("Searching your document..."):

                try:
                    response = requests.post(
                        f"{API_URL}/chat/ask",
                        json={"question": question},
                        timeout=120
                    )

                    response.raise_for_status()
                    result = response.json()

                    answer = result["answer"]
                    sources = result.get("sources", [])

                    # Display answer
                    st.markdown(answer)

                    # Display source references
                    if sources:

                        with st.expander("📚 View Sources"):

                            for source in sources:

                                st.write(
                                    f"📄 **{source['filename']}**"
                                )

                                st.caption(
                                    f"Page: {source['page_number']}"
                                )

                    # Save answer and sources in chat history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except requests.exceptions.RequestException as error:
                    st.error(f"Chat request failed: {error}")
