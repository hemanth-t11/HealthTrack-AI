
import streamlit as st
import pandas as pd
import json
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="HealthTrack AI",
    layout="centered"
)


# --------------------------------
# 2. Train Machine Learning Model
# --------------------------------

@st.cache_resource
def train_model():

    data = pd.read_csv("data/symptom_conditions.csv")

    if data.empty:
        raise ValueError("Dataset is empty")

    if data[["symptoms", "condition"]].isnull().any().any():
        raise ValueError("Dataset contains missing values")

    X = data["symptoms"]
    y = data["condition"]

    vectorizer = TfidfVectorizer()

    X_tfidf = vectorizer.fit_transform(X)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_tfidf, y)

    return vectorizer, model


# --------------------------------
# 3. Load Model
# --------------------------------

try:
    vectorizer, model = train_model()
    model_loaded = True

except Exception as error:
    print(f"Model loading error: {error}")
    model_loaded = False


# --------------------------------
# 4. Application Interface
# --------------------------------

st.title(" HealthTrack AI")

st.subheader("Patient Symptom Checker")




# --------------------------------
# 5. Symptom Input
# --------------------------------


symptoms = st.text_area(
    "Enter your symptoms to explore potential health conditions:",
    placeholder="Example: headache, nausea, fever...",
    height=120
)


# --------------------------------
# 6. Prediction
# --------------------------------

if st.button("Check Symptoms"):

    # Validate input
    if not symptoms.strip():

        st.error("Please enter at least one symptom")

    elif not model_loaded:

        st.error(
            "Unable to predict conditions at this time"
        )

    else:

        try:

            # Convert symptoms into numerical features
            symptom_features = vectorizer.transform([symptoms])

            # Check whether the input contains recognized vocabulary
            if symptom_features.nnz == 0:

                st.error(
                    "Unable to predict conditions at this time"
                )

            else:

                # Generate prediction probabilities
                probabilities = model.predict_proba(
                    symptom_features
                )[0]

                # Get condition labels
                conditions = model.classes_

                # Validate prediction results
                if len(probabilities) == 0:

                    st.error(
                        "Unable to predict conditions at this time"
                    )

                else:

                    # Combine conditions and probabilities
                    results = list(
                        zip(conditions, probabilities)
                    )

                    # Sort by highest probability
                    results.sort(
                        key=lambda x: x[1],
                        reverse=True
                    )

                    # Select top three predictions
                    top_predictions = results[:3]

                    if len(top_predictions) < 3:

                        st.error(
                            "Unable to predict conditions at this time"
                        )

                    else:

                        # Display results
                        st.success(
                            "Prediction completed successfully!"
                        )

                        st.header("Potential Health Conditions")

                        saved_results = []

                        for index, (condition, confidence) in enumerate(
                            top_predictions, start=1
                        ):

                            confidence_score = round(
                                float(confidence) * 100, 2
                            )

                            st.subheader(
                                f"{index}. {condition}"
                            )

                            st.write(
                                f"Confidence Score: {confidence_score}%"
                            )

                            st.progress(
                                float(confidence)
                            )

                            saved_results.append({
                                "condition": condition,
                                "confidence": confidence_score
                            })


                        # --------------------------------
                        # 7. Save Results
                        # --------------------------------

                        results_data = {
                            "date": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "symptoms": symptoms,
                            "predictions": saved_results
                        }

                        st.download_button(
                            label="Save Results",
                            data=json.dumps(
                                results_data,
                                indent=4
                            ),
                            file_name="healthtrack_results.json",
                            mime="application/json"
                        )

        except Exception as error:

            print(f"Prediction error: {error}")

            st.error(
                "Unable to predict conditions at this time"
            )


# --------------------------------
# 8. Medical Disclaimer
# --------------------------------

st.divider()

st.caption(
    "HealthTrack AI is an educational project and is not "
    "a medical diagnostic tool. Consult a qualified "
    "healthcare professional for medical advice."
)
