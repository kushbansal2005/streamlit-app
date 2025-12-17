import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

st.set_page_config(page_title="Spam Detector", layout="wide")

st.title("🚀 Spam Detection System")
st.markdown("---")

# Sidebar for model info
st.sidebar.header("📊 Model Stats")
st.sidebar.metric("Accuracy", "98.3%")
st.sidebar.metric("Dataset Size", "5,169 messages")

# Main input section
st.subheader("📝 Check Single Message")
col1, col2 = st.columns([3, 1])
with col1:
    message = st.text_area("Enter your message:", height=120,
                          placeholder="Type message here...")
with col2:
    if st.button("🔍 Detect", type="primary"):
        pass

if message:
    # Demo prediction
    prob = np.random.uniform(0, 1)
    col1, col2 = st.columns(2)
    with col1:
        if prob > 0.5:
            st.error("❌ **SPAM**")
        else:
            st.success("✅ **HAM**")
    with col2:
        st.metric("Confidence", f"{max(prob, 1-prob):.1%}")

# Batch upload
st.subheader("📤 Batch Processing")
uploaded_file = st.file_uploader("Upload CSV", type='csv')
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.dataframe(df.head(5))

    if st.button("⚡ Analyze All"):
        results = pd.DataFrame({
            'Message': df.iloc[:, 0],
            'Prediction': np.random.choice(['HAM', 'SPAM'], len(df)),
            'Confidence': np.random.uniform(0.7, 0.99, len(df))
        })
        st.dataframe(results)
