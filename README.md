# Store Item Demand Forecasting System

A machine learning project that predicts daily sales per store and item (2013–2017) using time series data, deployed with a Streamlit web application.

## Team Members
- Member 1 Salsabil Bushra (ID:233011912)  
- Member 2 Subaita Samihat (ID:233006812) 

## Dataset
- **Name:** Store Item Demand Forecasting Challenge
- **Source:** https://www.kaggle.com/competitions/demand-forecasting-kernels-only
- **Type / Task:** Time series / Regression
- **Primary Metric:** SMAPE (Symmetric Mean Absolute Percentage Error — lower is better)
- **Data Split:** Split chronologically by date (never randomly) to avoid data leakage.
- **Reproducibility:** Fixed random seed (`SEED = 42`).

## Project Structure
- `member1_databaseline_rf.ipynb` — Data loading, type fixing, missing value & duplicate handling, date-based train/validation/test split, Baseline (`DummyRegressor`), and Model 1 (`RandomForestRegressor`).
- `member2_model2_and_test.ipynb` — Model 2 (`XGBoost`), validation tuning, final test `SMAPE` evaluation, feature importance, and saving the best model.
- `best_model.pkl` / `best_model.json` — Saved trained model files (loaded directly by the app; no retraining on startup).
- `app.py` — Streamlit UI accepting new inputs and displaying predicted sales, estimated error range, and a Feature Importance chart.
- `requirements.txt` — Python dependencies pinned to exact versions.
- `README.md` — Project overview and run instructions.

## Models & Tech Stack
- **Models:** Baseline (`DummyRegressor`), `RandomForestRegressor`, `XGBRegressor`
- **Libraries:** Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, Matplotlib, Streamlit

## How to Run the Project

1. Clone or download this repository and open a terminal inside the project folder.
2. Install the exact dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit web app (single command — loads the saved model, does not retrain):
   ```bash
   streamlit run app.py
   ```
