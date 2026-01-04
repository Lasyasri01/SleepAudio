import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


# -------------------------------------------------
# SIMULATED DATASET (DEMO PURPOSE)
# -------------------------------------------------
n_samples = 100

# MFCC audio features (13)
mfcc_features = np.random.normal(size=(n_samples, 13))

# Additional contextual features
caffeine = np.random.randint(0, 400, size=(n_samples, 1))     # mg
tiredness = np.random.randint(0, 11, size=(n_samples, 1))     # 0–10
prev_sleep = np.random.uniform(3, 9, size=(n_samples, 1))     # hours

# Final input matrix
X = np.hstack([mfcc_features, caffeine, tiredness, prev_sleep])

# -------------------------------------------------
# SYNTHETIC TARGET: SLEEP QUALITY (0–10)
# -------------------------------------------------
y = (
    10
    - (caffeine.flatten() / 400) * 3
    - tiredness.flatten() * 0.5
    + prev_sleep.flatten() * 0.8
)

# Add noise & clamp
y = np.clip(y + np.random.normal(0, 0.5, size=y.shape), 0, 10)


# -------------------------------------------------
# TRAIN / TEST SPLIT
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -------------------------------------------------
# MODEL TRAINING
# -------------------------------------------------
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)


# -------------------------------------------------
# EVALUATION
# -------------------------------------------------
preds = model.predict(X_test)
rmse = mean_squared_error(y_test, preds, squared=False)
print(f"RMSE: {rmse:.2f}")


# -------------------------------------------------
# SAVE MODEL (CORRECT LOCATION)
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "sleep_quality_model.pkl")
joblib.dump(model, MODEL_PATH)

print("✅ Model saved to:", MODEL_PATH)
