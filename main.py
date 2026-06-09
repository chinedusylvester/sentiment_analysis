import streamlit as st
import pickle

# Load the trained pipeline (TF-IDF + Logistic Regression)
with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="😊"
)

# Title
st.title("🎮 Game Review Sentiment Analysis")

# Display image
st.image("x.png", use_container_width=True)

st.write("Enter a game review below to predict its sentiment.")

# User input
text = st.text_area("Enter your review here")

# Predict button
if st.button("Predict"):

    if text.strip() == "":
        st.warning("Please enter a review.")
    else:
        # The pipeline automatically performs TF-IDF transformation
        prediction = model.predict([text])[0]

        st.subheader("Prediction")

        if prediction == "Positive":
            st.success("😊 Positive")

        elif prediction == "Negative":
            st.error("😠 Negative")

        elif prediction == "Neutral":
            st.info("😐 Neutral")

        else:
            st.write(f"Prediction: {prediction}")