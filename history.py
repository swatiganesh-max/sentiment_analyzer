import streamlit as st
import os
import ssl
import warnings
import pandas as pd # New: for the history table

# 1. SSL BYPASS
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

warnings.filterwarnings("ignore")
os.environ['CURL_CA_BUNDLE'] = ''

from transformers import pipeline

# 2. Page Config
st.set_page_config(page_title="AI Mood Tracker", page_icon="🎭", layout="wide")

# Initialize Session State for History
if 'history' not in st.session_state:
    st.session_state.history = []

st.title("🎭 AI Sentiment & Emotion Analyzer")

# 3. Load Model
@st.cache_resource
def load_model():
    return pipeline("text-classification", model="bhadresh-savani/distilbert-base-uncased-emotion")

classifier = load_model()

# 4. Layout: Sidebar for History
with st.sidebar:
    st.header("📜 Analysis History")
    if st.session_state.history:
        # Convert history to a table
        df = pd.DataFrame(st.session_state.history)
        st.table(df)
        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.write("No history yet.")

# 5. Main App UI
user_text = st.text_area("What's on your mind?", placeholder="Type here...")

if st.button("Analyze Mood"):
    if user_text.strip():
        result = classifier(user_text)
        label = result[0]['label']
        score = result[0]['score']

        emoji_map = {
            "joy": "😊", "sadness": "😢", "anger": "😡", 
            "fear": "😨", "love": "🥰", "surprise": "😯"
        }
        
        mood = emoji_map.get(label, "😐")
        
        # Display Results
        st.divider()
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(label="Detected Emotion", value=f"{mood} {label.upper()}")
        
        with col2:
            st.write(f"**AI Confidence Level:** {score:.2%}")
            st.progress(score)

        # Save to History
        st.session_state.history.insert(0, {"Text": user_text[:30] + "...", "Emotion": label})
        
    else:
        st.warning("Please enter text.")
