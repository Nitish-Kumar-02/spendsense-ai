import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

BASE = r"C:\Users\aarav\Downloads\spendsense-ai"
OUT = os.path.join(BASE, "models", "health_model.pkl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
print("Saving to:", OUT)

rng = np.random.default_rng(42)
n = 3000
X = np.column_stack([
    np.clip(rng.normal(22, 12, n), 0, 60),
    np.clip(rng.normal(68, 18, n), 20, 125),
    np.clip(rng.normal(35, 22, n), 0, 98),
    np.clip(rng.normal(88, 12, n), 30, 100),
    np.clip(rng.normal(15, 10, n), 0, 50),
    np.clip(rng.normal(2.5, 1.8, n), 0, 12),
])
score = np.clip(X[:,0]*1.2 + (100-X[:,1])*0.35 + (100-X[:,2])*0.25 + X[:,3]*0.25 + X[:,4]*0.4 + X[:,5]*2, 0, 100)
y = np.where(score >= 70, "Excellent", np.where(score >= 50, "Good", np.where(score >= 35, "At Risk", "Critical")))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
m = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
m.fit(Xtr, ytr)
print("Accuracy:", round(accuracy_score(yte, m.predict(Xte)), 4))
joblib.dump(m, OUT)
print("Exists after save:", os.path.exists(OUT))
print("DONE")
