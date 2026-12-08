
import streamlit as st
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import predict_email

st.set_page_config(page_title="Email Spam Classifier", page_icon="📧")

st.title("📧 Email Spam Classifier")
st.write("Check whether an email is Spam or Ham using Machine Learning.")

email = st.text_area("Enter your email message:", height=150)

if st.button("Classify Email"):
    if email.strip():
        try:
            label, confidence = predict_email(email)

            if str(label).lower() == "spam":
                st.error(f"🚨 SPAM DETECTED")
            else:
                st.success(f"✅ THIS IS A HAM (LEGITIMATE) EMAIL")

            st.write(f"Confidence: {confidence:.2%}")

        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.warning("Please enter an email message.")
