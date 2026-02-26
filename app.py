import streamlit as st
import re
import joblib
from nltk.corpus import stopwords
from datetime import datetime

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"   # 👈 force sidebar open
)

# ---------------- LOAD MODEL ----------------
model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ---------------- PREMIUM CSS ----------------
st.markdown("""
<style>

/* Hide only menu & footer (NOT header) */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Animated Background */
.stApp {
    background: linear-gradient(-45deg, #667eea, #764ba2, #6a11cb, #2575fc);
    background-size: 400% 400%;
    animation: gradientBG 12s ease infinite;
}

@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.1);
    backdrop-filter: blur(10px);
    color: white;
}

/* Glass Card */
.glass {
    background: rgba(255,255,255,0.15);
    backdrop-filter: blur(20px);
    padding: 40px;
    border-radius: 25px;
    box-shadow: 0 8px 40px rgba(0,0,0,0.3);
    color: white;
}

.title {
    font-size: 48px;
    font-weight: 900;
}

.subtitle {
    font-size: 18px;
    opacity: 0.9;
    margin-bottom: 20px;
}

textarea {
    border-radius: 15px !important;
}

.stButton>button {
    width: 100%;
    border-radius: 15px;
    background: linear-gradient(90deg, #ff512f, #dd2476);
    color: white;
    font-size: 18px;
    height: 3em;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 6px 20px rgba(0,0,0,0.4);
}

.result-box {
    padding: 20px;
    border-radius: 20px;
    margin-top: 20px;
}

.footer {
    text-align: center;
    margin-top: 40px;
    color: white;
    opacity: 0.8;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("📊 Project Info")
    st.write("**Model:** Logistic Regression")
    st.write("**Vectorizer:** TF-IDF (5000 features)")
    st.write("**Dataset:** Fake & Real News Dataset")
    st.write("---")
    st.info("This AI analyzes news text and predicts whether it is Real or Fake using NLP techniques.")
    st.write("Built for Portfolio 🚀")

# ---------------- MAIN UI ----------------
st.markdown("<div class='glass'>", unsafe_allow_html=True)

st.markdown("<div class='title'>🧠 Fake News Detection AI</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Detect misleading news using NLP & Machine Learning</div>", unsafe_allow_html=True)

news = st.text_area("📰 Paste News Content Below", height=220)

if st.button("🚀 Analyze News"):
    if news.strip() == "":
        st.warning("Please enter some news text.")
    else:
        with st.spinner("Analyzing with AI model..."):
            cleaned = clean_text(news)
            vect = vectorizer.transform([cleaned])
            prediction = model.predict(vect)[0]
            confidence = model.predict_proba(vect)[0]

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if prediction == 1:
            conf = confidence[1]
            st.markdown(
                f"<div class='result-box' style='background:rgba(46,204,113,0.3)'>"
                f"<h2>🟢 REAL NEWS</h2>"
                f"<p><b>Confidence:</b> {conf*100:.2f}%</p>"
                f"<p><b>Analyzed at:</b> {timestamp}</p>"
                f"</div>",
                unsafe_allow_html=True
            )
        else:
            conf = confidence[0]
            st.markdown(
                f"<div class='result-box' style='background:rgba(231,76,60,0.3)'>"
                f"<h2>🔴 FAKE NEWS</h2>"
                f"<p><b>Confidence:</b> {conf*100:.2f}%</p>"
                f"<p><b>Analyzed at:</b> {timestamp}</p>"
                f"</div>",
                unsafe_allow_html=True
            )

        st.progress(conf)

        report = f"""
Fake News Detection Report
----------------------------
Prediction: {"REAL NEWS" if prediction==1 else "FAKE NEWS"}
Confidence: {conf*100:.2f}%
Date: {timestamp}

Input Text:
{news}
"""
        st.download_button(
            label="📄 Download Report",
            data=report,
            file_name="fake_news_report.txt",
            mime="text/plain"
        )

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='footer'>Built with ❤️ using NLP • ML • Streamlit | Portfolio Project 2026</div>", unsafe_allow_html=True)