"""
Titanic Survival Predictor - Streamlit Web Application

This app loads the pre-trained Scikit-learn pipeline from
`models/titanic_model.joblib` and provides a clean, user-friendly form
to predict whether a passenger would survive the Titanic disaster.

NOTE:
- This app only performs predictions (inference).
- To train or retrain the model, run `python train.py` separately.
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
MODEL_PATH = Path("models/titanic_model.joblib")

# Friendly UI labels mapped to the exact values expected by the trained model
PCLASS_OPTIONS = {
    "1st Class (Upper)": 1,
    "2nd Class (Middle)": 2,
    "3rd Class (Lower)": 3,
}

SEX_OPTIONS = {
    "Female": "female",
    "Male": "male",
}

EMBARKED_OPTIONS = {
    "Southampton (S)": "S",
    "Cherbourg (C)": "C",
    "Queenstown (Q)": "Q",
}

VALID_PCLASS = {1, 2, 3}
VALID_SEX = {"male", "female"}
VALID_EMBARKED = {"S", "C", "Q"}


# ---------------------------------------------------------------------------
# Model Loading, Validation & Prediction Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(model_path: str):
    """
    Load the saved Scikit-learn pipeline from disk.

    Uses Streamlit's cache_resource decorator so the model is loaded once
    and reused across interactions for faster performance.
    Returns (model, error_message).
    """
    path = Path(model_path)

    if not path.exists():
        return None, (
            f"Trained model file not found at `{model_path}`. "
            "Please run `python train.py` first to generate the model."
        )

    try:
        model = joblib.load(path)
        return model, None
    except Exception as exc:
        return None, (
            f"Could not load the model from `{model_path}`. "
            f"The file may be corrupted or incompatible. Details: {exc}"
        )


def validate_passenger_input(passenger_data: dict) -> list[str]:
    """
    Validate passenger input values before passing them to the model.

    Returns a list of human-readable error messages (empty list if valid).
    """
    errors: list[str] = []

    pclass = passenger_data.get("Pclass")
    sex = passenger_data.get("Sex")
    age = passenger_data.get("Age")
    sibsp = passenger_data.get("SibSp")
    parch = passenger_data.get("Parch")
    fare = passenger_data.get("Fare")
    embarked = passenger_data.get("Embarked")

    if pclass not in VALID_PCLASS:
        errors.append("Passenger Class must be 1, 2, or 3.")

    if sex not in VALID_SEX:
        errors.append("Sex must be either 'male' or 'female'.")

    if age is None or not (0.0 <= float(age) <= 100.0):
        errors.append("Age must be a number between 0 and 100.")

    if sibsp is None or not (0 <= int(sibsp) <= 10):
        errors.append("Siblings / Spouses Aboard must be between 0 and 10.")

    if parch is None or not (0 <= int(parch) <= 10):
        errors.append("Parents / Children Aboard must be between 0 and 10.")

    if fare is None or not (0.0 <= float(fare) <= 600.0):
        errors.append("Fare must be a number between 0 and 600.")

    if embarked not in VALID_EMBARKED:
        errors.append("Embarked Port must be 'S', 'C', or 'Q'.")

    return errors


def predict_survival(model, passenger_features: dict) -> tuple[int, float]:
    """
    Run binary survival prediction for a single passenger.

    Returns:
        prediction (int): 1 if Survived, 0 if Did Not Survive
        probability_survived (float): Probability of survival (0.0 to 1.0)
    """
    # Wrap the single passenger dictionary in a 1-row DataFrame
    # so column names match what the Scikit-learn pipeline expects.
    input_df = pd.DataFrame([passenger_features])
    prediction = int(model.predict(input_df)[0])
    probability_survived = float(model.predict_proba(input_df)[0][1])
    return prediction, probability_survived


# ---------------------------------------------------------------------------
# UI Styling & Display Components
# ---------------------------------------------------------------------------
def inject_custom_styles() -> None:
    """Apply clean, modern custom CSS that works well in both light and dark themes."""
    st.markdown(
        """
        <style>
        .main .block-container {
            max-width: 900px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .hero-card {
            background: linear-gradient(135deg, #0f2942 0%, #1d4e78 100%);
            color: #ffffff;
            padding: 1.75rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 24px rgba(15, 41, 66, 0.18);
        }
        .hero-card h1 {
            margin: 0 0 0.45rem 0;
            font-size: 2rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-card p {
            margin: 0;
            font-size: 1.02rem;
            line-height: 1.5;
            color: #e2ecf5;
        }
        .result-card {
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            margin-top: 1rem;
            margin-bottom: 1rem;
            border-left: 6px solid;
        }
        .result-survived {
            background-color: rgba(22, 163, 74, 0.12);
            border-left-color: #16a34a;
        }
        .result-not-survived {
            background-color: rgba(220, 38, 38, 0.12);
            border-left-color: #dc2626;
        }
        .result-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.8;
            margin-bottom: 0.25rem;
            font-weight: 600;
        }
        .result-title {
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0;
        }
        .result-survived .result-title {
            color: #15803d;
        }
        .result-not-survived .result-title {
            color: #b91c1c;
        }
        .section-caption {
            font-size: 0.9rem;
            opacity: 0.8;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(model_loaded: bool) -> None:
    """Render a helpful sidebar with model status and feature explanations."""
    with st.sidebar:
        st.header("About This App")
        st.write(
            "This beginner-friendly Machine Learning web app uses a saved "
            "**Scikit-learn Logistic Regression pipeline** to estimate a "
            "passenger's chance of surviving the 1912 Titanic disaster."
        )

        st.divider()
        st.subheader("Model Status")
        if model_loaded:
            st.success("Model loaded from `models/titanic_model.joblib`")
        else:
            st.error("Model file unavailable")

        st.divider()
        st.subheader("Feature Guide")
        st.markdown(
            "- **Pclass**: Ticket class (1st = Upper, 2nd = Middle, 3rd = Lower)\n"
            "- **Sex**: Passenger's sex\n"
            "- **Age**: Age in years\n"
            "- **SibSp**: Siblings or spouses traveling aboard\n"
            "- **Parch**: Parents or children traveling aboard\n"
            "- **Fare**: Ticket price paid\n"
            "- **Embarked**: Boarding port (S = Southampton, C = Cherbourg, Q = Queenstown)"
        )

        st.divider()
        st.caption(
            "Disclaimer: Predictions are statistical estimates based on "
            "historical dataset patterns and are for educational purposes only."
        )


def render_prediction_result(prediction: int, probability_survived: float, passenger_data: dict) -> None:
    """Display the prediction banner, probability percentage, progress bar, and summary."""
    survival_pct = probability_survived * 100
    not_survival_pct = (1.0 - probability_survived) * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.markdown(
            """
            <div class="result-card result-survived">
                <div class="result-label">Model Prediction</div>
                <div class="result-title">Survived</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="result-card result-not-survived">
                <div class="result-label">Model Prediction</div>
                <div class="result-title">Did Not Survive</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Display key probability metrics side by side
    metric_col1, metric_col2 = st.columns(2)
    with metric_col1:
        st.metric(label="Survival Probability", value=f"{survival_pct:.1f}%")
    with metric_col2:
        st.metric(label="Non-Survival Probability", value=f"{not_survival_pct:.1f}%")

    # Visual probability bar (expects a value between 0.0 and 1.0)
    st.caption(f"Estimated chance of survival: **{survival_pct:.1f}%**")
    st.progress(min(max(probability_survived, 0.0), 1.0))

    # Expandable summary of the inputs that produced this prediction
    with st.expander("View submitted passenger details"):
        family_count = passenger_data["SibSp"] + passenger_data["Parch"]
        summary_df = pd.DataFrame(
            [
                {
                    "Passenger Class": passenger_data["Pclass"],
                    "Sex": passenger_data["Sex"].capitalize(),
                    "Age": passenger_data["Age"],
                    "Siblings/Spouses": passenger_data["SibSp"],
                    "Parents/Children": passenger_data["Parch"],
                    "Family Aboard": family_count,
                    "Fare": f"{passenger_data['Fare']:.2f}",
                    "Embarked": passenger_data["Embarked"],
                }
            ]
        )
        st.dataframe(summary_df, hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Titanic Survival Predictor",
        page_icon="🚢",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    inject_custom_styles()

    # Hero header with project title and description
    st.markdown(
        """
        <div class="hero-card">
            <h1>🚢 Titanic Survival Predictor</h1>
            <p>
                Enter a passenger's details below to predict whether they would have
                survived the RMS Titanic disaster and view their estimated survival
                probability using a trained Machine Learning model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load the pre-trained model pipeline safely
    model, load_error = load_model(str(MODEL_PATH))
    render_sidebar(model_loaded=(model is not None))

    if load_error:
        st.error(load_error)
        st.info("You can still preview the passenger form below, but prediction is disabled until the model is available.")

    # Passenger details input form
    with st.container(border=True):
        st.subheader("Passenger Details")
        st.markdown(
            '<p class="section-caption">Fill in the information below and click '
            '<strong>Predict Survival</strong>.</p>',
            unsafe_allow_html=True,
        )

        with st.form("passenger_form"):
            col1, col2 = st.columns(2, gap="large")

            with col1:
                st.markdown("**Personal & Ticket Info**")
                pclass_label = st.selectbox(
                    "Passenger Class",
                    options=list(PCLASS_OPTIONS.keys()),
                    index=2,
                    help="Ticket class reflects socio-economic status (1st = Upper, 2nd = Middle, 3rd = Lower).",
                )
                sex_label = st.selectbox(
                    "Sex",
                    options=list(SEX_OPTIONS.keys()),
                    index=0,
                    help="Passenger's sex as recorded in the dataset.",
                )
                age = st.number_input(
                    "Age (years)",
                    min_value=0.0,
                    max_value=100.0,
                    value=28.0,
                    step=1.0,
                    format="%.1f",
                    help="Passenger's age in years (0 to 100).",
                )
                fare = st.number_input(
                    "Fare",
                    min_value=0.0,
                    max_value=600.0,
                    value=32.0,
                    step=1.0,
                    format="%.2f",
                    help="Ticket price paid by the passenger.",
                )

            with col2:
                st.markdown("**Family & Boarding Info**")
                sibsp = st.number_input(
                    "Siblings / Spouses Aboard",
                    min_value=0,
                    max_value=10,
                    value=0,
                    step=1,
                    help="Number of siblings or spouses traveling with the passenger.",
                )
                parch = st.number_input(
                    "Parents / Children Aboard",
                    min_value=0,
                    max_value=10,
                    value=0,
                    step=1,
                    help="Number of parents or children traveling with the passenger.",
                )
                embarked_label = st.selectbox(
                    "Embarked Port",
                    options=list(EMBARKED_OPTIONS.keys()),
                    index=0,
                    help="Port where the passenger boarded the Titanic.",
                )

            st.write("")
            submitted = st.form_submit_button(
                "Predict Survival",
                type="primary",
                use_container_width=True,
            )

    # Handle form submission safely
    if submitted:
        if model is None:
            st.warning(
                "Cannot generate a prediction because the trained model file "
                "(`models/titanic_model.joblib`) is missing or could not be loaded."
            )
            return

        passenger_data = {
            "Pclass": PCLASS_OPTIONS[pclass_label],
            "Sex": SEX_OPTIONS[sex_label],
            "Age": float(age),
            "SibSp": int(sibsp),
            "Parch": int(parch),
            "Fare": float(fare),
            "Embarked": EMBARKED_OPTIONS[embarked_label],
        }

        validation_errors = validate_passenger_input(passenger_data)
        if validation_errors:
            for err in validation_errors:
                st.error(err)
            return

        try:
            prediction, probability_survived = predict_survival(model, passenger_data)
        except Exception as exc:
            st.error(f"An error occurred while making the prediction: {exc}")
            return

        render_prediction_result(prediction, probability_survived, passenger_data)


if __name__ == "__main__":
    main()
