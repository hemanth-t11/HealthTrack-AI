import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Step 1: Load dataset
data = pd.read_csv("data/symptom_conditions.csv")

print("Dataset Shape:", data.shape)
print("\nMissing Values:")
print(data.isnull().sum())

print("\nCondition Distribution:")
print(data["condition"].value_counts())


# Step 2: Separate features and target
X = data["symptoms"]
y = data["condition"]


# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# Step 4: TF-IDF Transformation
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# Step 5: Train Logistic Regression
model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed!")


# Step 6: Make predictions
y_pred = model.predict(X_test_tfidf)


# Step 7: Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation")
print("-------------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Step 8: Train final model using complete dataset
final_vectorizer = TfidfVectorizer()

X_full = final_vectorizer.fit_transform(X)

final_model = LogisticRegression(max_iter=1000)

final_model.fit(X_full, y)

print("\nFinal Model Trained Successfully!")


# Step 9: Test sample prediction
sample_symptoms = ["headache nausea sensitivity to light"]

sample_features = final_vectorizer.transform(sample_symptoms)

prediction = final_model.predict(sample_features)

print("\nSample Symptoms:", sample_symptoms[0])
print("Predicted Condition:", prediction[0])


# Step 10: Predict Top 3 Conditions with Confidence Scores

def predict_conditions(symptoms):

    # Convert user symptoms into numerical features
    symptom_features = final_vectorizer.transform([symptoms])

    # Get prediction probabilities
    probabilities = final_model.predict_proba(symptom_features)[0]

    # Get condition names
    conditions = final_model.classes_

    # Combine conditions and probabilities
    results = list(zip(conditions, probabilities))

    # Sort by highest probability
    results.sort(key=lambda x: x[1], reverse=True)

    # Return top 3 predictions
    top_predictions = results[:3]

    return top_predictions


# Test the function
sample_symptoms = "headache nausea sensitivity to light"

predictions = predict_conditions(sample_symptoms)

print("\nTop 3 Potential Conditions:")
print("--------------------------------")

for condition, confidence in predictions:
    print(f"{condition}: {confidence * 100:.2f}%")