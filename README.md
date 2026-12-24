# Titanic Survival Predictor

A beginner-level Machine Learning project built with Python, Pandas, NumPy, Scikit-learn, and Streamlit to predict passenger survival (binary classification).

> **Current Status:** Project structure is set up. No dataset has been added yet and no model has been trained yet.

## Project Structure

```text
Titanic-Survival-Predictor/
├── data/              # Place the Titanic dataset CSV here (e.g., data/train.csv)
├── models/            # Saved trained model pipelines (generated after training)
├── notebooks/         # Exploratory data analysis and experiment notebooks
├── app.py             # Streamlit web UI and prediction helper
├── train.py           # Data loading, preprocessing, and model training scaffold
├── requirements.txt   # Python package dependencies
└── README.md          # Project documentation
```

## Setup

1. Activate your virtual environment (if using `.venv` on Windows PowerShell):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## Next Steps (Not Run Yet)

1. Place the Titanic passenger CSV dataset inside `data/` as `data/train.csv`.
2. Train the model:

   ```powershell
   python train.py
   ```

3. Launch the Streamlit app:

   ```powershell
   streamlit run app.py
   ```
