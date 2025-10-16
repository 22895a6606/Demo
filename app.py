import streamlit as st
import pdfplumber
from transformers import pipeline
import os

# -----------------------------
# Config
# -----------------------------
st.set_page_config(page_title="StudyMate", layout="wide")
st.title("📘 StudyMate - Your AI-Powered Academic Assistant")

# -----------------------------
# Load IBM Instruct Model
# -----------------------------
@st.cache_resource
def load_model():
    return pipeline(
        "text2text-generation",
        model="ibm/granite-13b-instruct-v2",
        token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        max_new_tokens=256,
        do_sample=True,
        temperature=0.3,
    )

nlp_pipeline = load_model()

# -----------------------------
# PDF Text Extractor
# -----------------------------
def extract_text_from_pdf(file):
    with pdfplumber.open(file) as pdf:
        text = "\n".join(page.extract_text() for page in pdf.pages if page.extract_text())
    return text

# -----------------------------
# Sidebar for Upload
# -----------------------------
st.sidebar.header("📄 Upload PDFs")
uploaded_files = st.sidebar.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)

# -----------------------------
# Store all PDF content
# -----------------------------
all_text = ""
if uploaded_files:
    for file in uploaded_files:
        file_text = extract_text_from_pdf(file)
        all_text += f"\n\n--- Content from {file.name} ---\n\n{file_text}"

# -----------------------------
# Ask a Question
# -----------------------------
if all_text:
    st.subheader("❓ Ask a question about your materials")
    user_question = st.text_input("Enter your question here...")

    if user_question:
        with st.spinner("Thinking..."):
            prompt = (
                f"You are an academic assistant. Use the provided study material below to answer the user's question.\n\n"
                f"### Study Material:\n{all_text[:4000]}...\n\n"  # truncate to avoid token overflow
                f"### Question:\n{user_question}\n\n"
                f"### Answer:"
            )
            response = nlp_pipeline(prompt)[0]['generated_text']
            st.markdown("### 🧠 Answer")
            st.write(response)

else:
    st.info("👈 Upload your PDF documents to begin.")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("📚 StudyMate | Built with 💙 using Streamlit and IBM Instruct on Hugging Face")
