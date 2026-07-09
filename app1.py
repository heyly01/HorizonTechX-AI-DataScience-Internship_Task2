import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Page Configuration
# ----------------------------

st.set_page_config(
    page_title="FAQ Chatbot",
    layout="wide"
)

# ----------------------------
# Session State
# ----------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ----------------------------
# Custom Styling
# ----------------------------

st.markdown("""
<style>

.main-title{
    text-align:center;
    font-size:48px;
    font-weight:bold;
    color:#2E8B57;
}

.subtitle{
    text-align:center;
    color:#666666;
    font-size:18px;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------
# Load FAQ Data
# ----------------------------

faq_df = pd.read_csv("faq_data.csv")

questions = faq_df["question"]

vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(
    questions
)

# ----------------------------
# Functions
# ----------------------------

def get_answer(user_question):

    user_vector = vectorizer.transform(
        [user_question]
    )

    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )

    best_match_index = similarity_scores.argmax()

    confidence_score = similarity_scores.max()

    if confidence_score > 0.30:

        answer = faq_df.iloc[
            best_match_index
        ]["answer"]

    else:

        answer = (
            "Sorry, I could not find a suitable answer."
        )

    return answer, confidence_score

# ----------------------------
# Sidebar
# ----------------------------

st.sidebar.title("FAQ Assistant")

st.sidebar.write(
    """
    Ask questions based on the FAQ dataset.
    The chatbot uses TF-IDF and cosine similarity
    to find the most relevant answer.
    """
)

if st.sidebar.button("Clear Chat"):

    st.session_state.chat_history = []
    st.rerun()

# ----------------------------
# Header
# ----------------------------

st.markdown(
    '<p class="main-title">FAQ Chatbot</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Frequently Asked Questions Assistant</p>',
    unsafe_allow_html=True
)

st.divider()

# ----------------------------
# User Input
# ----------------------------

user_question = st.chat_input(
    "Enter your question..."
)

# ----------------------------
# Process Question
# ----------------------------

if user_question:

    answer, confidence_score = get_answer(
        user_question
    )

    st.session_state.chat_history.append(
        {
            "question": user_question,
            "answer": answer,
            "confidence": round(
                confidence_score * 100,
                2
            )
        }
    )

# ----------------------------
# Display Chat
# ----------------------------

for chat in st.session_state.chat_history:

    with st.chat_message("user"):

        st.write(
            chat["question"]
        )

    with st.chat_message("assistant"):

        st.write(
            chat["answer"]
        )

        st.caption(
            f"Confidence Score: {chat['confidence']}%"
        )

# ----------------------------
# FAQ Dataset Viewer
# ----------------------------

with st.expander(
    "View FAQ Dataset"
):

    st.dataframe(
        faq_df,
        use_container_width=True
    )