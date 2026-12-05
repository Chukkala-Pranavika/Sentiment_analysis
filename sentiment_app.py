"""Streamlit web application for 3-class Sentiment Analysis."""

import sys
from pathlib import Path

import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.pkl"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import clean_batch, clean_text  # noqa: E402, F401 (clean_batch required to unpickle)


st.set_page_config(page_title="Sentiment Analysis", page_icon="📊")

LABELS = {-1: "Negative", 0: "Neutral", 1: "Positive"}


@st.cache_resource
def load_pipeline():
    """Load the trained preprocessing + TF-IDF + classifier pipeline."""
    return joblib.load(MODEL_PATH)


pipe = load_pipeline()

st.title("📊 Sentiment Analysis using Machine Learning")
st.markdown(
    """
Classifies text as 😊 Positive, 😐 Neutral or 😞 Negative.
Enter your text below and click **Predict Sentiment**.
"""
)

with st.sidebar:
    st.header("About Project")
    st.write(
        """
Dataset: Twitter Sentiment Dataset (27k tweets)

Final model: Logistic Regression, tuned with GridSearchCV
(compared with Naive Bayes and SVM)

Techniques:
- Text cleaning
- Stopword removal (negations kept)
- Lemmatization
- TF-IDF with unigrams + bigrams
"""
    )
    st.header("Sample Texts")
    st.info("I really enjoyed this course and learned a lot.")
    st.info("The service was average and acceptable.")
    st.info("The product quality was poor and disappointing.")

user_input = st.text_area("Enter your text:")

if user_input:
    st.write("Words:", len(user_input.split()), "| Characters:", len(user_input))

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
        st.stop()

    st.write("Processed text:")
    st.code(clean_text(user_input))

    probs = pipe.predict_proba([user_input])[0]
    classes = list(pipe.classes_)
    sentiment = LABELS[classes[probs.argmax()]]

    if sentiment == "Positive":
        st.success("😊 Positive")
    elif sentiment == "Negative":
        st.error("😞 Negative")
    else:
        st.info("😐 Neutral")

    st.caption(f"Confidence: {probs.max():.0%}")
    if probs.max() < 0.5:
        st.warning("Low confidence: the model is unsure about this text.")

    st.bar_chart({LABELS[c]: float(p) for c, p in zip(classes, probs)})

with st.expander("ℹ About This Project"):
    st.write(
        """
NLP steps: lowercasing, URL removal, stopword removal (negations kept),
lemmatization, TF-IDF vectorization (unigrams + bigrams).
Classifier: Logistic Regression with balanced class weights,
tuned with GridSearchCV.
"""
    )
