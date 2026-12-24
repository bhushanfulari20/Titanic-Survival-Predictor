"""
Titanic Survival Predictor - Streamlit User Interface Scaffold

This app keeps prediction logic separate from the UI and safely checks
whether a trained model file exists before making predictions.

NOTE: No model has been trained yet. Run `python train.py` after adding
the Titanic dataset to `data/train.csv`.
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/titanic_model.joblib")


def load_model(model_path: Path = MODEL_PATH):
    """Load the saved Scikit-learn pipeline if it exists."""
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def predict_survival(model, passenger_features: dict) -> tuple[int, float]:
    """Run a binary survival prediction and return (predicted_class, probability_survived)."""
    input_df = pd.DataFrame([passenger_features])
    prediction = int(model.predict(input_df)[0])
    probability_survived = float(model.predict_proba(input_df)[0][1])
    return prediction, probability_survived


def main() -> None:
    st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
    st.title("Titanic Survival Predictor")
    st.write(
        "Enter passenger details below to predict survival using a "
        "Scikit-learn binary classification model."
    )

    model = load_model(MODEL_PATH)
    if model is None:
        st.info(
            "No trained model found yet (`models/titanic_model.joblib`). "
            "Add your dataset to `data/train.csv` and run `python train.py` first."
        )

    with st.form("passenger_form"):
        col1, col2 = st.columns(2)

        with col1:
            pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3], index=2)
            sex = st.selectbox("Sex", ["male", "female"])
            age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
            fare = st.number_input("Fare", min_value=0.0, value=32.0, step=1.0)

        with col2:
            sibsp = st.number_input("Siblings / Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
            parch = st.number_input("Parents / Children Aboard (Parch)", min_value=0, max_value=10, value=0)
            embarked = st.selectbox("Port of Embarkation (Embarked)", ["S", "C", "Q"])

        submitted = st.form_submit_button("Predict Survival")

    if submitted:
        if model is None:
            st.warning("Cannot predict yet because the model has not been trained.")
            return

        passenger_data = {
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked,
        }
        prediction, probability = predict_survival(model, passenger_data)

        if prediction == 1:
            st.success(f"Predicted: Survived ({probability * 100:.1f}% probability)")
        else:
            st.error(f"Predicted: Did Not Survive ({probability * 100:.1f}% survival probability)")


if __name__ == "__main__":
    main()
