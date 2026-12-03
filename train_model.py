import os
import joblib
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

os.makedirs("models", exist_ok=True)

np.random.seed(42)

# Generate sample academic data
count = 3000

attendance = np.random.uniform(30, 100, count)
study_hours = np.random.uniform(0, 12, count)
assignments = np.random.uniform(20, 100, count)
previous_score = np.random.uniform(20, 100, count)
sleep_hours = np.random.uniform(3, 10, count)

# Synthetic score formula for demonstration
scores = (
    attendance * 0.20
    + study_hours * 3.0
    + assignments * 0.20
    + previous_score * 0.35
    + sleep_hours * 0.8
    + np.random.normal(0, 5, count)
)

scores = np.clip(scores, 0, 100)

X = np.column_stack([
    attendance,
    study_hours,
    assignments,
    previous_score,
    sleep_hours
])

y = scores

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Model evaluation")
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("R2:", round(r2_score(y_test, predictions), 3))

joblib.dump(model, "models/student_model.pkl")

print("Model successfully saved!")
