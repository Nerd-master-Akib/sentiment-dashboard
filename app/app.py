import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
import re

st.set_page_config(
    page_title="AI Sentiment Dashboard",
    page_icon="💬",
    layout="wide"
)

model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

REVIEW_COLUMN_ALIASES = (
    "review",
    "review_text",
    "tweet_text",
    "full_text",
    "text",
    "content",
    "comment",
    "message",
)


def find_review_column(columns):
    normalized_columns = {
        str(column).strip().lower(): column
        for column in columns
    }
    for alias in REVIEW_COLUMN_ALIASES:
        if alias in normalized_columns:
            return normalized_columns[alias]
    return None


def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    return text

st.title("💬 AI Sentiment Analysis Dashboard")

st.markdown(
    """
    Analyze movie reviews using Machine Learning.
    """
)

review = st.text_area(
    "Enter Review",
    height=150
)

if st.button("Analyze Sentiment"):

    cleaned = clean_text(review)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probs = model.predict_proba(vector)[0]

    classes = model.classes_

    results = pd.DataFrame({
        "Sentiment": classes,
        "Probability": probs
    })

    if prediction == "positive":
        st.success("😊 Positive Sentiment")
    else:
        st.error("😡 Negative Sentiment")

    confidence = max(probs) * 100

    st.metric(
        "Confidence Score",
        f"{confidence:.2f}%"
    )

    fig = px.bar(
        results,
        x="Sentiment",
        y="Probability",
        title="Prediction Confidence"
    )

    st.plotly_chart(fig, use_container_width=True)



st.header("📁 Batch Review Analysis")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing review text",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    review_column = find_review_column(df.columns)

    if review_column is None:

        st.error(
            "CSV must contain a review text column such as 'review', "
            "'review_text', 'tweet_text', 'full_text', 'text', 'content', "
            "'comment', or 'message'."
        )

    else:

        if review_column != "review":
            df = df.rename(columns={review_column: "review"})

        df["review"] = df["review"].astype(str).str.strip()
        df = df[df["review"] != ""]

        if df.empty:

            st.error("The selected review column does not contain any text.")
            st.stop()

        reviews = df["review"].apply(clean_text)

        vectors = vectorizer.transform(reviews)

        predictions = model.predict(vectors)

        df["prediction"] = predictions

        st.subheader("Prediction Results")
        st.dataframe(df)

        counts = df["prediction"].value_counts()

        fig = px.pie(
            values=counts.values,
            names=counts.index,
            title="Sentiment Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

        csv = df.to_csv(index=False)

        st.download_button(
            label="📥 Download Results",
            data=csv,
            file_name="sentiment_results.csv",
            mime="text/csv"
        )
