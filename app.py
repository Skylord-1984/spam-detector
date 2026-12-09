import streamlit as st
import joblib
from preprocess import clean

model = joblib.load("spam_model.joblib")

st.title("📩 Spam Message Detector")
st.write("Paste a message below to check if it's spam.")

msg = st.text_area("Message", height=150)

if st.button("Check"):
    if not msg.strip():
        st.warning("Please enter a message.")
    else:
        text = clean(msg)
        pred = model.predict([text])[0]
        spam_prob = model.predict_proba([text])[0][1]
        if pred == 1:
            st.error(f"🚨 SPAM (confidence: {spam_prob:.1%})")
        else:
            st.success(f"✅ NOT SPAM (spam probability: {spam_prob:.1%})")