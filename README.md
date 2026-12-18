# AI-Based SMS Spam Detection System Using Machine Learning

## Project Overview

The AI-Based SMS Spam Detection System is a machine-learning application developed to automatically identify and classify SMS messages as either spam or legitimate (ham).

The system uses Natural Language Processing (NLP), TF-IDF vectorization and machine-learning algorithms to analyse SMS messages and predict whether they are unwanted or legitimate.

## Problem Statement

Spam messages have become a common problem for mobile phone users. Some contain fraudulent offers, misleading information and suspicious links. This project aims to provide an automated approach to identifying and classifying suspicious SMS messages.

## Project Objectives

- Collect and preprocess an SMS dataset.
- Convert text messages into numerical features using TF-IDF.
- Train and compare different machine-learning algorithms.
- Evaluate the performance of the trained models.
- Develop a web application for SMS spam detection.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorizer
- Streamlit
- Joblib
- Google Colab
- Visual Studio Code

## Machine Learning Algorithms

Four algorithms were trained and compared:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Support Vector Machine (SVM)
4. Random Forest

**Selected Model:** Support Vector Machine (SVM).

## Model Performance

The selected model achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 98.16% |
| Precision | 98.28% |
| Recall | 87.02% |
| F1-Score | 92.31% |

The model was selected based on its cross-validation F1-score.

## Project Structure

```text
AI-Based-SMS-Spam-Detection-System/
│
├── Dataset/
│   ├── spam.csv
│   └── cleaned_spam.csv
│
├── Notebook/
│   └── AI_Spam_Detection_.ipynb
│
├── models/
│   ├── spam_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── model_metrics.json
│
├── app.py
└── .gitignore
```

## How the System Works

1. The user enters an SMS message.
2. The system preprocesses the text.
3. TF-IDF converts the message into numerical features.
4. The trained SVM model analyses the features.
5. The system displays the prediction as SPAM or LEGITIMATE.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Mhiztadavid/AI-Based-SMS-Spam-Detection-System.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Based-SMS-Spam-Detection-System
```

### 3. Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn joblib
```

### 4. Run the Application

```bash
streamlit run app.py
```

## Project Limitations

- The system is trained specifically on SMS messages.
- It may occasionally misclassify messages.
- Its performance depends on the quality and diversity of the training dataset.

## Future Improvements

- Train with larger and more diverse SMS datasets.
- Explore additional machine-learning algorithms.
- Improve the user interface.
- Further improve spam detection performance.

## Author

David okocha

Frontend Web Developer | Machine Learning Enthusiast

## Acknowledgement

This project was developed as part of an academic project to explore the practical application of Artificial Intelligence and Machine Learning in SMS spam detection.
