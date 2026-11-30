# HealthTrack AI – Patient Symptom Checker

## Project Overview

HealthTrack AI is a simple machine learning-based web application that allows users to enter their symptoms and view potential health conditions with associated confidence scores.

The application uses a mock symptom-condition dataset and a Logistic Regression model to generate predictions. It provides a simple interface built using Streamlit.

This project was developed as a demonstration of basic machine learning and web application development.

## Features

- Enter symptoms through a simple input form.
- Validate symptom input before making predictions.
- Predict potential health conditions using machine learning.
- Display the top three predicted conditions with confidence scores.
- Save prediction results as a JSON file.
- Handle empty inputs and prediction errors.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Streamlit

## Project Structure

```text
HealthTrack_AI/
│
├── data/
│   └── symptom_conditions.csv
│
├── app.py
├── model_training.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Machine Learning Approach

The application uses a simple text classification approach.

### 1. Dataset

A mock dataset containing 32 symptom-condition records across eight health conditions was created.

### 2. Text Preprocessing

TF-IDF (Term Frequency-Inverse Document Frequency) is used to convert symptom descriptions into numerical features.

### 3. Model Training

Logistic Regression is used as the classification algorithm to learn patterns between symptoms and corresponding health conditions.

### 4. Prediction

When a user enters symptoms:

1. The input is transformed using the trained TF-IDF vectorizer.
2. The Logistic Regression model generates prediction probabilities.
3. The conditions are sorted by probability.
4. The top three potential conditions and their scores are displayed.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/hemanth-t11/HealthTrack-AI.git
```

### 2. Navigate to the Project Folder

```bash
cd HealthTrack_AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Example Usage

**Input:**

```text
headache nausea sensitivity to light
```

**Output:**

The application displays the three highest-ranked potential conditions with their respective confidence scores.

The actual predictions and scores depend on the trained model.

Users can download the prediction results using the **Save Results** button in JSON format.

## Error Handling

The application handles the following cases:

- Empty symptom input displays:

  `Please enter at least one symptom`

- When the model cannot process the input or generate predictions, it displays:

  `Unable to predict conditions at this time`

## Model Evaluation

The Logistic Regression model was evaluated using a train-test split.

The evaluation included:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

The model was subsequently trained using the complete mock dataset for application predictions.

## AI Usage

I used ChatGPT as a supporting tool during the development of this project.

**How I used AI:**
- To create and explore the mock symptom-condition dataset.
- To understand machine learning concepts such as TF-IDF and Logistic Regression.
- To troubleshoot Python errors during development.
- To get guidance on improving error handling and application functionality.
- To review and improve project documentation.

**My contribution:**
- Worked on the machine learning workflow.
- Developed the Streamlit application.
- Integrated symptom input, predictions, confidence scores, and result downloads.
- Ran the application and tested its functionality.

I reviewed the suggestions, made necessary changes, and tested the application against the project requirements.

## Limitations

- The application uses a small mock dataset.
- Predictions are limited to patterns learned from the available training data.
- Confidence scores are model probabilities and are not medically validated.
- The application is intended for educational demonstration only.

## Disclaimer

HealthTrack AI is not a medical diagnostic tool. Its predictions should not be used to diagnose or treat medical conditions. Always consult a qualified healthcare professional for medical advice.
