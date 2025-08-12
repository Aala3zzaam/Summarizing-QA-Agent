import streamlit as st
from summarizer import load_summarizer, summarize_text
from qa import load_qa_model, answer_question


@st.cache_resource
def get_summarizer():
    return load_summarizer()

@st.cache_resource
def get_qa_model():
    return load_qa_model()

summarizer = get_summarizer()
qa_model = get_qa_model()


st.set_page_config(layout="wide")
st.markdown("""
    <style>
    div[data-testid="stApp"] {
        background-color: #061729;
        color: white;
    }
    label, span, p {
        color: white !important;
    }
    textarea {
        color: white !important;
        background-color: #0b2239 !important;
        border: 1.5px solid #0d3b66;
        border-radius: 8px;
        padding: 10px;
        font-size: 16px;
    }
    ::placeholder {
        color: #cccccc !important;
        opacity: 1;
    }
    div.stButton > button {
        background-color: #0d3b66;
        color: white;
        border: none;
        padding: 0.5em 1.5em;
        border-radius: 8px;
        font-weight: bold;
        cursor: pointer;
        transition: background-color 0.3s ease;
    }
    div.stButton > button:hover {
        background-color: #092b4c;
        color: white;
    }
    div.stFileUploader {
        background-color: #0b2239;
        border: 1.5px solid #0d3b66;
        border-radius: 8px;
        padding: 10px;
        color: white;
    }
    div.stFileUploader label {
        color: white !important;
    }
    div.stFileUploader section {
        background-color: #0b2239 !important;
        color: white !important;
    }
    div.stFileUploader section span {
        color: white !important;
    }
    div.stFileUploader button {
        background-color: #0d3b66 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5em 1.5em !important;
        font-weight: bold !important;
        cursor: pointer !important;
        transition: background-color 0.3s ease !important;
    }
    div.stFileUploader button:hover {
        background-color: #092b4c !important;
        color: white !important;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown(
    """
    <h1 style='color: #ffffff; text-align: center; 
               text-shadow: 2px 2px 4px #000000;'>Text Summarizer and QA Agent</h1>
    """,
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.markdown("🖋 Enter The Text")
    text = st.text_area(
        "",
        height=150,
        placeholder="Type your text here",
    )

    uploaded_file = st.file_uploader("Or Upload a text file", type=["txt", "pdf"])

    if uploaded_file and uploaded_file.type == "text/plain":
        text = uploaded_file.read().decode("utf-8")

    if st.button("Summarize") and text.strip():
        summary = summarize_text(summarizer, text)
        st.subheader("Summary")
        st.write(summary)

    st.write("Ask a Question")
    question = st.text_area(
        "",
        height=50,
        placeholder="Ask your question here"
    )

    if st.button("Ask") and text.strip() and question.strip():
        answer, score = answer_question(qa_model, question, text)
        st.write(f"Answer is: {answer}")
        st.write(f"Score is: {score:.2f}")
