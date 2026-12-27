# Titanic Survival Predictor

A beginner-friendly Machine Learning web application that predicts whether a passenger would have survived the 1912 RMS Titanic disaster using Python, Pandas, Scikit-learn, and Streamlit.

> **Current Status:** The Titanic training dataset is available at `data/titanic/train.csv`, and the Logistic Regression model pipeline is trained and saved at `models/titanic_model.joblib`.

## Features

- **End-to-End ML Pipeline (`train.py`)**: Separates data loading, preprocessing (median/most-frequent imputation, scaling, and one-hot encoding), model training, evaluation, and saving.
- **Interactive Web App (`app.py`)**: Clean Streamlit interface with a passenger details form, input validation, graceful error handling, a clear **Survived / Did Not Survive** prediction card, survival probability percentage, progress bar, and an expandable input summary.
- **Exploratory Data Analysis (`notebooks/titanic_eda.ipynb`)**: Beginner-friendly notebook exploring survival distribution, gender, passenger class, and age with charts.

## Technologies Used

- **Python** — Core programming language
- **Pandas & NumPy** — Data loading and analysis
- **Scikit-learn** — Preprocessing pipeline and Logistic Regression model
- **Joblib** — Saving and loading the trained model pipeline
- **Streamlit** — Interactive web user interface
- **Matplotlib & Seaborn** — Data visualization in the EDA notebook

## Project Structure

```text
Titanic-Survival-Predictor/
├── data/
│   └── titanic/
│       ├── train.csv              # Training dataset (891 rows, 12 columns)
│       ├── test.csv               # Test dataset
│       └── gender_submission.csv  # Sample submission format
├── models/
│   └── titanic_model.joblib       # Saved trained Scikit-learn pipeline
├── notebooks/
│   └── titanic_eda.ipynb          # Beginner-friendly EDA notebook
├── app.py                         # Streamlit web application
├── train.py                       # Data preprocessing and model training script
├── requirements.txt               # Python package dependencies
├── .gitignore                     # Excludes virtual envs, cache, and secrets
└── README.md                      # Project documentation
```

## Model Evaluation Metrics

Evaluated on the held-out 20% stratified test split (`random_state=42`) using the saved pipeline (`models/titanic_model.joblib`) with features `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, and `Embarked`:

| Metric | Score | Meaning |
|---|---:|---|
| **Accuracy** | `0.8045` (80.45%) | Overall percentage of correct predictions |
| **Precision** | `0.7931` (79.31%) | When predicting *Survived*, how often the model is right |
| **Recall** | `0.6667` (66.67%) | Out of everyone who actually survived, how many the model caught |
| **F1-score** | `0.7244` (72.44%) | Balance between precision and recall |

## Getting Started

1. **Activate the virtual environment** (Windows PowerShell):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**:

   ```powershell
   streamlit run app.py
   ```

   *(Optional)* To retrain and overwrite `models/titanic_model.joblib` from `data/titanic/train.csv`:

   ```powershell
   python train.py
   ```
