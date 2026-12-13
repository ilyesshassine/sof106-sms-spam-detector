import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(page_title="SMS Spam Detector", page_icon="🔍")

folder = Path(__file__).resolve().parent
models = {
    "#1 Naive Bayes - 98.26% accuracy": joblib.load(folder / "best_model.pkl"),
    "#2 K-Nearest Neighbors (K=7) - 97.10% accuracy": joblib.load(folder / "knn_sms_spam_k7.pkl"),
    "#3 Decision Tree - 96.81% accuracy": joblib.load(folder / "decision_tree_pipeline.pkl"),
}

st.success("Machine learning model loaded successfully!")

st.title("SMS Spam Detector")

st.divider()

st.write("Check whether a text message is Spam or Ham!")

algorithm = st.selectbox("Select algorithm", list(models))
model = models[algorithm]

message = st.text_area("Enter your SMS message below:")

st.subheader("Your message is just one click away from being checked!")

if st.button("Detect"):

    if not message.strip():
        st.warning("Please enter a message:")

    else:
      prediction = model.predict([message])[0]

      if prediction == 1 or prediction == "spam":
        st.error("CAREFUL🚨, This message is classified as Spam!")

      else:
        st.success("YAY✅, This message is classified as Ham!")

