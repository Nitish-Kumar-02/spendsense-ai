# SpendSense AI - Intelligent Personal Finance Copilot

## Live Demo
PASTE YOUR STREAMLIT LINK HERE AFTER HOSTING

## Problem
Salary disappears due to food delivery, shopping and forgotten subscriptions. SpendSense AI finds money leaks, forecasts spending and creates a savings plan.

## Features
- Automatic transaction categorization with TF-IDF and Random Forest
- Unusual spending detection with Isolation Forest
- 30-day spending forecast with HistGradientBoostingRegressor
- Financial health classification with Random Forest
- Subscription leak detector
- CSV upload with automatic categorization
- AI money advisor
- Savings simulator

## Run Locally
python -m pip install -r requirements.txt
python train_models.py
streamlit run app.py
Open http://localhost:8501

## Files
app.py - Streamlit dashboard
train_models.py - Data generation and model training
requirements.txt - Python packages
Dockerfile - Deployment setup

## Tech Stack
Python, Streamlit, Pandas, NumPy, Scikit-learn, Plotly

## Limitations
Synthetic demo data. Educational project, not financial advice.
