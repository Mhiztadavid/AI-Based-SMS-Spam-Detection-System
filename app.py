import streamlit as st
import joblib
import json
import re
import pandas as pd
from pathlib import Path

# Configure the application page
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Load and cache the saved model files
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_DIR / "spam_model.pkl")
    tfidf = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")

    with open(MODEL_DIR / "model_metrics.json", "r") as file:
        metrics = json.load(file)

    return model, tfidf, metrics


model, tfidf, metrics = load_model()


# Function to preprocess and classify a message
def predict_message(message):

    if not isinstance(message, str) or not message.strip():
        return None

    processed = message.lower()
    processed = re.sub(r"\s+", " ", processed).strip()

    vectorized = tfidf.transform([processed])

    prediction = model.predict(vectorized)[0]

    return prediction

# Application sidebar and navigation
with st.sidebar:
    st.title("🛡️ AI Spam Detector")
    st.caption("Intelligent Message Classification")

    st.divider()

    page = st.radio(
        "Navigation",
        ["Spam Detector", "Model Performance", "About Project"]
    )

    st.divider()

    # Display system information
    st.subheader("System Information")
    st.write("Model:", metrics["model"])
    st.write("Dataset:", metrics["dataset_size"], "messages")

    st.success("AI Model Active")


# Spam detection page
if page == "Spam Detector":

    st.title("🛡️ AI Spam Detection System")

    st.write(
        "Analyze messages using artificial intelligence "
        "and machine learning."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", metrics["dataset_size"])
    col2.metric("Models Compared", 4)
    col3.metric("Classification Types", 2)

    st.divider()

    st.subheader("Analyze a Message")

    message = st.text_area(
        "Enter your message or email:",
        placeholder="Type or paste your message here...",
        height=200
    )

    # Validate and classify the user's message
    if st.button("Analyze Message", type="primary"):

        if not message.strip():
            st.warning("Please enter a valid message.")

        else:
            prediction = predict_message(message)

            st.subheader("Analysis Result")

            if prediction == "spam":
                st.error("🚨 SPAM DETECTED")
                st.write(
                    "This message may contain suspicious "
                    "or unwanted content."
                )

            else:
                st.success("✅ LEGITIMATE MESSAGE")
                st.write(
                    "This message is unlikely to be spam."
                )

    st.divider()

    st.caption(
        "This AI system provides predictions and may "
        "occasionally misclassify messages."
    )

    st.caption(
        "Trained on SMS data. Email predictions are experimental."
    )



# Model Performance page
elif page == "Model Performance":

    st.title("📊 Model Performance")
    st.write(
        "Evaluation results of the selected machine learning "
        "model used for SMS spam detection."
    )

    st.divider()

    # Display model information
    st.subheader("Selected Machine Learning Model")
    st.info(f"Best Performing Model: {metrics['model']}")

    # Display evaluation metrics
    st.subheader("Performance Evaluation")

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    col2.metric(
        "Precision",
        f"{metrics['precision']:.2%}"
    )

    col3.metric(
        "Recall",
        f"{metrics['recall']:.2%}"
    )

    col4.metric(
        "F1-Score",
        f"{metrics['f1_score']:.2%}"
    )

    st.divider()

    # Display performance chart
    st.subheader("Model Evaluation Chart")

    performance_data = {
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        "Score": [
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1_score"]
        ]
    }

    performance_df = pd.DataFrame(performance_data)

    st.bar_chart(
        performance_df.set_index("Metric")
    )

    st.divider()

    # Dataset information
    st.subheader("Dataset Information")

    st.write(
        f"Total SMS messages used: {metrics['dataset_size']}"
    )

    st.caption(
        "Performance metrics are based on the trained "
        "SMS spam detection model."
    )




# About Project page
elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.write(
        "An AI-based system designed to identify and "
        "classify unwanted SMS messages using machine learning."
    )

    st.divider()

    # Project Overview
    st.subheader("📌 Project Overview")

    st.write(
        """
        The AI-Based SMS Spam Detection System is a machine
        learning application developed to identify unwanted
        and potentially fraudulent text messages.

        The system analyses the content of an SMS message
        and automatically classifies it into two categories:
        Spam and Ham (Legitimate).

        It uses Natural Language Processing (NLP) techniques
        and machine learning algorithms to analyse text
        messages and make predictions.
        """
    )

    st.divider()

    # Problem Statement
    st.subheader("⚠️ Problem Statement")

    st.write(
        """
        The increasing use of SMS communication has also
        created opportunities for unwanted and fraudulent
        messages.

        Manually identifying suspicious messages can be
        difficult and time-consuming.

        This project addresses the problem by developing
        an automated system that can analyse SMS messages
        and identify potential spam messages.
        """
    )

    st.divider()

    # Project Objectives
    st.subheader("🎯 Project Objectives")

    objectives = [
        "To collect and prepare an SMS spam dataset.",
        "To preprocess and clean SMS text messages.",
        "To convert text messages into numerical features using TF-IDF.",
        "To train and compare different machine learning algorithms.",
        "To evaluate the performance of the trained models.",
        "To develop a Streamlit application for SMS spam detection."
    ]

    for objective in objectives:
        st.markdown(f"- {objective}")

    st.divider()

    # Technologies Used
    st.subheader("💻 Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Programming Language**")
        st.write("Python")

        st.markdown("**Machine Learning**")
        st.write("Scikit-learn")

        st.markdown("**Data Processing**")
        st.write("Pandas and NumPy")

    with col2:
        st.markdown("**Web Application**")
        st.write("Streamlit")

        st.markdown("**Text Processing**")
        st.write("TF-IDF Vectorization")

        st.markdown("**Model Storage**")
        st.write("Joblib")

    st.divider()

    # How the System Works
    st.subheader("⚙️ How the System Works")

    st.markdown(
        """
        1. The user enters an SMS message into the application.

        2. The message is converted to lowercase and
           unnecessary spaces are removed.

        3. TF-IDF converts the message into numerical features.

        4. The trained machine learning model analyses
           the numerical representation.

        5. The system predicts whether the message is
           Spam or Ham.

        6. The prediction is displayed to the user.
        """
    )

    st.divider()

    # Project Limitations
    st.subheader("📖 Project Limitations")

    st.write(
        """
        The system was trained using an SMS spam dataset.
        Its predictions depend on the quality and variety
        of the training data.

        The system may occasionally misclassify messages,
        particularly when analysing messages with wording
        or patterns that are different from those in
        the training dataset.
        """
    )

    st.divider()

    st.caption(
        "AI-Based SMS Spam Detection System | "
        "Developed using Python, Machine Learning and Streamlit."
    )
