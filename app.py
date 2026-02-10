import streamlit as st
import tensorflow as tf
import joblib
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 1. Load the Tokenizer and Model
# We use caching so it doesn't reload every time you click a button
@st.cache_resource
def load_assets():
    try:
        # Load the dictionary (Words -> Numbers)
        tokenizer = joblib.load('tokenizer.pkl')
        # Load the Brain (The Neural Network)
        model = tf.keras.models.load_model('fake_review_lstm.keras')
        return tokenizer, model
    except OSError:
        return None, None

tokenizer, model = load_assets()

# 2. Preprocessing Config (Must match your training!)
MAX_LENGTH = 200
TRUNC_TYPE = 'post'
PADDING_TYPE = 'post'

# 3. Streamlit UI
st.set_page_config(page_title="Deep Learning Fake Review Detector", page_icon="🧠", layout="centered")

st.title("🧠 Fake Review Detector (Deep Learning Edition)")
st.markdown("This app uses a **Bi-Directional LSTM Neural Network** to analyze sentence structure and context.")

if model is None:
    st.error("🚨 Model files not found! Please run the saving code in your notebook.")
    st.stop()

user_input = st.text_area("Paste a review here:", height=200)

if st.button("Analyze Review"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        with st.spinner("Reading and thinking..."):
            # --- A. Preprocessing (Text -> Numbers) ---
            # 1. Convert words to sequences of integers
            sequences = tokenizer.texts_to_sequences([user_input])
            # 2. Pad to ensure length is exactly 200
            padded = pad_sequences(sequences, maxlen=MAX_LENGTH, padding=PADDING_TYPE, truncating=TRUNC_TYPE)
            
            # --- B. Prediction ---
            prediction = model.predict(padded)[0][0] # Returns a float between 0 and 1
            
            # --- C. Output ---
            st.divider()
            
            # In our training: 0 = Real, 1 = Fake ('CG')
            # So if prediction is closer to 1 (e.g., 0.9), it's Fake.
            confidence = prediction * 100
            
            if prediction > 0.5:
                st.error(f"🚨 **FAKE Review Detected**")
                st.metric("Confidence Score", f"{confidence:.2f}% (Likelihood of being Fake)")
                st.info("The neural network detected patterns consistent with computer-generated text.")
            else:
                st.success(f"✅ **Real Review**")
                st.metric("Confidence Score", f"{(1-prediction)*100:.2f}% (Likelihood of being Real)")
                st.info("The neural network believes this text was written by a human.")

st.sidebar.info("Model: Bi-Directional LSTM v2\nAccuracy: ~90%")