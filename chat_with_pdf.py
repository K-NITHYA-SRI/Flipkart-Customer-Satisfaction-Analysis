
import os
import tempfile
import streamlit as st

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")

st.title("📄 Chat with your PDF")
st.write("Upload a technical manual and ask questions about its contents.")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY is not configured.")
    st.stop()

Settings.llm = GoogleGenAI(
    model="gemini-3.8-flash",
    api_key=api_key
)

Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

uploaded_file = st.file_uploader("Upload your technical manual (PDF)", type=["pdf"])

if uploaded_file:
    if st.session_state.get("pdf_name") != uploaded_file.name:
        st.session_state.pop("chat_engine", None)

        with st.spinner("Reading PDF and creating document index..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.getvalue())
                pdf_path = temp_file.name

            try:
                documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
                index = VectorStoreIndex.from_documents(documents)

                st.session_state.chat_engine = index.as_chat_engine(
                    chat_mode="context",
                    verbose=False
                )

                st.session_state.pdf_name = uploaded_file.name
                st.session_state.messages = []

                st.success("PDF processed successfully!")

            except Exception as e:
                st.session_state.pop("chat_engine", None)
                st.error(f"Error processing PDF: {e}")

            finally:
                if os.path.exists(pdf_path):
                    os.remove(pdf_path)

    if "chat_engine" in st.session_state:
        st.subheader(f"Chatting with: {uploaded_file.name}")

        for message in st.session_state.get("messages", []):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask a question about your PDF...")

        if question:
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching the PDF..."):
                    try:
                        response = st.session_state.chat_engine.chat(question)
                        answer = str(response)
                        st.markdown(answer)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as e:
                        st.error(f"Error generating answer: {e}")
