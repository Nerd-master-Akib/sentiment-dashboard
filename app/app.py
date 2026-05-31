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
    "Upload a CSV file containing a 'review' column",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    if "review" not in df.columns:

        st.error("CSV must contain a column named 'review'")

    else:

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