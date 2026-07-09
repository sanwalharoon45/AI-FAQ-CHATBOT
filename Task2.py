import streamlit as st
import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")

st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ---------- Custom CSS ----------
st.markdown("""
<style>
.stApp{
    background: linear-gradient(135deg, #141E30, #243B55);
}

.main-title{
    text-align:center;
    color:white;
    font-size:45px;
    font-weight:bold;
}

.subtitle{
    text-align:center;
    color:#d9d9d9;
    font-size:18px;
    margin-bottom:25px;
}

.user-msg{
    background:#00C9A7;
    color:white;
    padding:12px;
    border-radius:15px;
    margin:10px 0;
}

.bot-msg{
    background:#F8FAFC;
    color:#222;
    padding:12px;
    border-radius:15px;
    margin:10px 0;
    border-left:6px solid #00C9A7;
}
</style>
""", unsafe_allow_html=True)

# ---------- Load Data ----------
df = pd.read_csv("faq.csv")

lemmatizer = WordNetLemmatizer()

def clean(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    stop = set(stopwords.words("english"))
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop]
    return " ".join(words)

df["clean"] = df["Question"].apply(clean)

vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform(df["clean"])

def chatbot(question):
    q = clean(question)
    q_vec = vectorizer.transform([q])
    score = cosine_similarity(q_vec, matrix)
    index = score.argmax()

    if score[0][index] < 0.2:
        return "Sorry, I couldn't find an answer."

    return df.iloc[index]["Answer"]

# ---------- Header ----------
st.markdown('<div class="main-title">🤖 AI FAQ Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Ask me anything from the FAQ database.</div>', unsafe_allow_html=True)

# ---------- Chat History ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

question = st.chat_input("Type your question here...")

if question:
    answer = chatbot(question)

    st.session_state.messages.append(("user", question))
    st.session_state.messages.append(("bot", answer))

for sender, message in st.session_state.messages:
    if sender == "user":
        st.markdown(f'<div class="user-msg">🧑 <b>You:</b><br>{message}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-msg">🤖 <b>Bot:</b><br>{message}</div>', unsafe_allow_html=True)
        
        