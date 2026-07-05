# sentiment-dashboard
AI-powered sentiment analysis dashboard that classifies text reviews as positive or negative using Machine Learning, with interactive visualizations and CSV batch analysis.
# AI Sentiment Analysis Dashboard

A Machine Learning project that predicts sentiment from movie reviews.

## Features

- Sentiment Prediction
- Confidence Score
- Interactive Charts
- CSV Upload Analysis
- Common review and social export column detection
- Word Cloud Visualization
- Streamlit Dashboard

## Tech Stack

- Python
- Scikit-Learn
- Streamlit
- Plotly
- Pandas

## Run

pip install -r requirements.txt

python src/train.py

streamlit run app/app.py

## CSV Upload Format

Batch analysis accepts a CSV file with review text in `review`, `review_text`,
`tweet_text`, `full_text`, `text`, `content`, `comment`, or `message`.

```csv
tweet_text
"The movie pacing was excellent"
"The ending felt rushed"
```
