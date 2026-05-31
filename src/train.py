import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

from preprocess import clean_text  
df = pd.read_csv("data/IMDB Dataset.csv")
print(df.head()) 
df['cleaned'] = df['review'].apply(clean_text)
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned'])
y = df['sentiment'] 


## Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))


joblib.dump(model, open("models/model.pkl", "wb"))
joblib.dump(vectorizer, open("models/vectorizer.pkl", "wb"))