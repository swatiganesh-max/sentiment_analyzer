import streamlit as st
import os
import ssl
import warnings

# =====================================================
# 1. ULTIMATE SSL BYPASS (Must be at the very top)
# =====================================================
# This tells all Python libraries to ignore SSL certificates
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Disable warnings so they don't clutter your Streamlit UI
warnings.filterwarnings("ignore")
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['PYTHONHTTPSVERIFY'] = '0'

# Specific fix for Hugging Face Hub library
import requests
from huggingface_hub import configure_http_backend

def backend_factory() -> requests.Session:
    session = requests.Session()
    session.verify = False  # Force ignore SSL for this session
    return session

configure_http_backend(backend_factory=backend_factory)
# =====================================================

from transformers import pipeline

# 2. Page Configuration
st.set_page_config(page_title="AI Emotion Detector", page_icon="🎭")
st.title("🎭 AI Sentiment & Emotion Analyzer")
st.info("Note: The first run may take 2-5 minutes to download the AI model.")

# 3. Load the AI Model (Cached)
@st.cache_resource
def load_model():
    # We use a standard sentiment pipeline with the specific emotion model
    return pipeline(
        "text-classification", 
        model="bhadresh-savani/distilbert-base-uncased-emotion"
    )

# 4. App Logic
try:
    classifier = load_model()
    
    user_text = st.text_area("Enter text to analyze:", placeholder="How are you feeling today?")

    if st.button("Analyze Mood"):
        if user_text.strip():
            with st.spinner("AI is thinking..."):
                result = classifier(user_text)
                label = result[0]['label']
                score = result[0]['score']

                # Emoji mapping for better UI
                emoji_map = {
                    "joy": "😊 Joy", "sadness": "😢 Sadness",
                    "anger": "😡 Anger", "fear": "😨 Fear",
                    "love": "🥰 Love", "surprise": "😯 Surprise"
                }
                
                display_label = emoji_map.get(label, label.capitalize())
                
                st.success(f"Result: **{display_label}**")
                st.write(f"Confidence Level: {score:.2%}")
        else:
            st.warning("Please enter some text first!")

except Exception as e:
    st.error("The network is still blocking the model download.")
    st.code(str(e))
    st.info("Try connecting to a personal hotspot or home Wi-Fi for the first download.")