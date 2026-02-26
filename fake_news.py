import pandas as pd
import re
import joblib
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load datasets
fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

fake["label"] = 0
real["label"] = 1

df = pd.concat([fake, real], ignore_index=True)
df = df[["text", "label"]]

# Stopwords
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model & vectorizer
joblib.dump(model, "model/fake_news_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("✅ Model and Vectorizer saved successfully")

# -------- LOAD MODEL --------
loaded_model = joblib.load("model/fake_news_model.pkl")
loaded_vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

# -------- USER INPUT --------
print("\n🔎 Fake News Detection System")
news = input("Enter news text: ")

cleaned_news = clean_text(news)
vectorized_news = loaded_vectorizer.transform([cleaned_news])

prediction = loaded_model.predict(vectorized_news)[0]
confidence = loaded_model.predict_proba(vectorized_news)[0]

if prediction == 1:
    print("\n🟢 Prediction: REAL NEWS")
    print(f"Confidence: {confidence[1]*100:.2f}%")
else:
    print("\n🔴 Prediction: FAKE NEWS")
    print(f"Confidence: {confidence[0]*100:.2f}%")
