import os
import random
from datetime import datetime, timedelta
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

def generate_data(path="data/transactions.csv"):
    random.seed(42)
    np.random.seed(42)
    merchants = {
        "Food Delivery": ["Zomato", "Swiggy", "Domino's", "Pizza Hut", "McDonald's", "Burger King"],
        "Groceries": ["Blinkit", "Zepto", "BigBasket", "DMart", "Amazon Fresh", "Local Kirana"],
        "Transport": ["Uber", "Ola", "Rapido", "Metro Card", "Petrol Pump", "Parking"],
        "Shopping": ["Amazon", "Flipkart", "Myntra", "Meesho", "IKEA", "Decathlon"],
        "Entertainment": ["BookMyShow", "PVR Cinemas", "Steam", "Concert Tickets"],
        "Bills": ["Electricity Bill", "Water Bill", "Mobile Recharge", "Broadband", "Gas Bill"],
        "Health": ["Apollo Pharmacy", "Pharmacy", "Gym", "Doctor Consultation", "Lab Tests"],
    }
    ranges = {"Food Delivery": (150, 900), "Groceries": (250, 2200), "Transport": (80, 700), "Shopping": (400, 6000), "Entertainment": (250, 1800), "Bills": (300, 3500), "Health": (200, 2500)}
    weights = {"Food Delivery": 22, "Groceries": 24, "Transport": 16, "Shopping": 8, "Entertainment": 10, "Bills": 10, "Health": 10}
    subs = [("Netflix", 649), ("Spotify", 119), ("YouTube Premium", 129), ("ChatGPT Plus", 1699), ("Gym Membership", 1500), ("Cloud Storage", 199)]
    rows = []
    start = datetime.now() - timedelta(days=364)
    cats = list(weights)
    ws = list(weights.values())
    def add(d, m, desc, c, amt, t):
        rows.append({"date": d.strftime("%Y-%m-%d"), "merchant": m, "description": desc, "category": c, "amount": round(float(amt), 2), "type": t})
    for i in range(365):
        d = start + timedelta(days=i)
        if d.day == 1:
            add(d, "Employer", "Monthly salary credited", "Salary", 60000, "Income")
        if d.day == 2:
            add(d, "House Rent", "Monthly house rent", "Rent", 18000, "Expense")
        for m, amt in subs:
            if d.day == (sum(ord(ch) for ch in m) % 27) + 1:
                add(d, m, "Monthly subscription renewal", "Subscriptions", amt, "Expense")
        for _ in range(random.randint(1, 5)):
            c = random.choices(cats, weights=ws)[0]
            m = random.choice(merchants[c])
            lo, hi = ranges[c]
            add(d, m, f"UPI payment to {m}", c, np.random.uniform(lo, hi), "Expense")
        if random.random() < 0.015:
            add(d, "Amazon", "Unexpected big purchase", "Shopping", np.random.uniform(8000, 15000), "Expense")
    df = pd.DataFrame(rows).sort_values("date")
    df.to_csv(path, index=False)
    return df

if os.path.exists("data/transactions.csv"):
    df = pd.read_csv("data/transactions.csv", parse_dates=["date"])
else:
    df = generate_data()
    df["date"] = pd.to_datetime(df["date"])

print(f"Dataset: {len(df)} rows")
df["text"] = (df["merchant"].astype(str) + " " + df["description"].astype(str)).str.lower()
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["category"], test_size=0.2, random_state=42, stratify=df["category"])
category_model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)), ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))])
category_model.fit(X_train, y_train)
print("Category Accuracy:", round(accuracy_score(y_test, category_model.predict(X_test)), 4))
joblib.dump(category_model, "models/category_model.pkl")

expenses = df[df["type"] == "Expense"].copy()
category_map = {c: i for i, c in enumerate(sorted(expenses["category"].unique()))}
expenses["hour"] = expenses["date"].dt.hour
expenses["weekday"] = expenses["date"].dt.weekday
expenses["category_code"] = expenses["category"].map(category_map)
anomaly_model = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
anomaly_model.fit(expenses[["amount", "hour", "weekday", "category_code"]].values)
joblib.dump(anomaly_model, "models/anomaly_model.pkl")
joblib.dump(category_map, "models/category_map.pkl")
print("Anomaly model saved")

daily = expenses.groupby("date")["amount"].sum()
idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
daily = daily.reindex(idx, fill_value=0)
fd = pd.DataFrame({"date": daily.index, "amount": daily.values})
fd["lag1"] = fd["amount"].shift(1)
fd["lag7"] = fd["amount"].shift(7)
fd["roll7"] = fd["amount"].shift(1).rolling(7).mean()
fd["weekday"] = fd["date"].dt.weekday
fd["day"] = fd["date"].dt.day
fd = fd.dropna()
X = fd[["lag1", "lag7", "roll7", "weekday", "day"]].values
y = fd["amount"].values
split = int(len(X) * 0.8)
forecast_model = HistGradientBoostingRegressor(random_state=42)
forecast_model.fit(X[:split], y[:split])
print("Forecast MAE:", round(mean_absolute_error(y[split:], forecast_model.predict(X[split:])), 2))
joblib.dump(forecast_model, "models/forecast_model.pkl")

rng = np.random.default_rng(42)
n = 3000
health = pd.DataFrame({
    "savings_rate": np.clip(rng.normal(22, 12, n), 0, 60),
    "expense_ratio": np.clip(rng.normal(68, 18, n), 20, 125),
    "credit_utilization": np.clip(rng.normal(35, 22, n), 0, 98),
    "on_time_rate": np.clip(rng.normal(88, 12, n), 30, 100),
    "investment_ratio": np.clip(rng.normal(15, 10, n), 0, 50),
    "emergency_fund_months": np.clip(rng.normal(2.5, 1.8, n), 0, 12),
})
score = health["savings_rate"] * 1.2 + (100 - health["expense_ratio"]) * 0.35 + (100 - health["credit_utilization"]) * 0.25 + health["on_time_rate"] * 0.25 + health["investment_ratio"] * 0.4 + health["emergency_fund_months"] * 2
health["score"] = np.clip(score, 0, 100)
health["label"] = np.where(health["score"] >= 70, "Excellent", np.where(health["score"] >= 50, "Good", np.where(health["score"] >= 35, "At Risk", "Critical")))
feats = ["savings_rate", "expense_ratio", "credit_utilization", "on_time_rate", "investment_ratio", "emergency_fund_months"]
X_train, X_test, y_train, y_test = train_test_split(health[feats].values, health["label"].values, test_size=0.2, random_state=42, stratify=health["label"])
health_model = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
health_model.fit(X_train, y_train)
print("Health Accuracy:", round(accuracy_score(y_test, health_model.predict(X_test)), 4))
joblib.dump(health_model, "models/health_model.pkl")
print("DONE: All models saved. Run: streamlit run app.py")
