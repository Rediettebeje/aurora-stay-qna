
import os

import streamlit as st
import requests


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:7860").strip().rstrip("/")


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Aurora Stays",
    page_icon="🏨",
    layout="wide"
)


# ---------------------------------------------------------
# Sidebar  -  Model parameters
# ---------------------------------------------------------

with st.sidebar:

    st.header("⚙️ Parameters")

    k = st.slider(
        "k (chunks to retrieve)",
        min_value=1,
        max_value=10,
        value=2,
        help="Number of relevant chunks fetched from the vector store."
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Higher values make the output more creative; lower values make it more focused."
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64,
        help="Maximum number of tokens in the generated answer."
    )


# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------

st.title("🏨 Aurora Stays")
st.write("Ask a question about Aurora Stays policies.")


# ---------------------------------------------------------
# Response type selection (two options only)
# ---------------------------------------------------------

response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)


# ---------------------------------------------------------
# Query input
# ---------------------------------------------------------

query = st.text_input(
    "Your question",
    placeholder="e.g., What is the pet fee at ASH-SEA Pike?"
)


# ---------------------------------------------------------
# Submit
# ---------------------------------------------------------

if st.button("Submit", type="primary"):

    if not query.strip():
        st.warning("Please enter a question.")

    elif not BACKEND_URL:
        st.error("Set BACKEND_URL to the trusted RAG API address.")

    else:

        # Pick endpoint
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        # Build request payload with parameters
        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Thinking…"):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=(5, 130),
                    allow_redirects=False
                )

        except requests.exceptions.Timeout:
            st.error("The RAG API request timed out. Please try again.")
        except requests.exceptions.RequestException:
            st.error(
                "Unable to connect to the RAG API. "
                "Please make sure the backend service is running."
            )

        else:
            if response.status_code != 200:
                st.error(f"Unable to get a response from the RAG API. Status code: {response.status_code}")
            else:
                try:
                    result = response.json()
                except ValueError:
                    st.error("The RAG API returned invalid JSON.")
                else:
                    valid_answer = isinstance(result, dict) and isinstance(result.get("answer"), str)
                    chunks = result.get("relevant_chunks") if isinstance(result, dict) else None
                    valid_chunks = isinstance(chunks, list) and all(isinstance(chunk, str) for chunk in chunks)
                    if not valid_answer or (response_type != "Answer only" and not valid_chunks):
                        st.error("The RAG API returned an unexpected response format.")
                    else:
                        st.subheader("Answer")
                        st.write(result["answer"])
                        if response_type == "Answer + Relevant Chunks":
                            st.subheader("Relevant Chunks")
                            for i, chunk in enumerate(chunks, start=1):
                                with st.expander(f"Chunk {i}"):
                                    st.write(chunk)
