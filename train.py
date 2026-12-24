"""
Titanic Survival Predictor - Data Preprocessing & Model Training Scaffold

This script keeps data loading, preprocessing, model training, and saving
in separate, beginner-friendly functions.

NOTE:
- Expects the Titanic dataset at `data/titanic/train.csv`.
- Saves the trained pipeline to `models/titanic_model.joblib` when run.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Paths relative to the project root
DATA_PATH = Path("data/titanic/train.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "titanic_model.joblib"

# Standard columns commonly expected for Titanic binary classification
TARGET_COLUMN = "Survived"
NUMERIC_FEATURES = ["Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked"]


def load_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Titanic dataset from a CSV file into a Pandas DataFrame."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Please add the Titanic CSV dataset to the data/ folder first."
        )
    return pd.read_csv(csv_path)


def build_preprocessor() -> ColumnTransformer:
    """Create a Scikit-learn preprocessing pipeline for numeric and categorical columns."""
    # Numeric columns: fill missing values with median, then standardize scale
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical columns: fill missing values with most frequent value, then one-hot encode
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features (X) and binary target label (y)."""
    required_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {missing_columns}")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def train_model(df: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Split data, train a Logistic Regression pipeline, and return model + evaluation metrics."""
    X, y = prepare_features_and_target(df)

    # 80/20 stratified train-test split keeps the Survived ratio consistent in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Combine preprocessing and Logistic Regression into a single Scikit-learn Pipeline
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    # Fit the pipeline only on the training set to avoid data leakage
    model_pipeline.fit(X_train, y_train)

    # Evaluate the trained pipeline on the unseen test set
    y_pred = model_pipeline.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
    }
    return model_pipeline, metrics


def save_model(model: Pipeline, model_path: Path = MODEL_PATH) -> None:
    """Save the trained Scikit-learn pipeline to disk using joblib."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)


def main() -> None:
    """Run the end-to-end training and evaluation workflow."""
    print(f"Loading dataset from '{DATA_PATH}'...")
    df = load_data(DATA_PATH)
    print(f"Loaded dataset with shape: {df.shape}")

    print("Training Logistic Regression pipeline...")
    model, metrics = train_model(df)

    print("\n--- Evaluation Metrics (Test Set) ---")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1_score']:.4f}")

    save_model(model, MODEL_PATH)
    print(f"\nSaved trained pipeline to '{MODEL_PATH}'.")


if __name__ == "__main__":
    main()
