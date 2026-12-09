import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

os.makedirs("models", exist_ok=True)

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

model = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

print("Health Accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 4))
joblib.dump(model, "models/health_model.pkl")
print("DONE: models/health_model.pkl created")
