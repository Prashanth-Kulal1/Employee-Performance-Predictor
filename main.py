import os
import pandas as pd
from sklearn.model_selection import train_test_split
import joblib
import matplotlib.pyplot as plt

# Import modules
from src.data_generator import generate_data
from src.preprocessing import preprocess_data
from src.model import train_model
from src.evaluate import evaluate_model

# Create folders if not exist
os.makedirs("data", exist_ok=True)
os.makedirs("images", exist_ok=True)
os.makedirs("models", exist_ok=True)

# -------------------------
# 1. GENERATE DATA
# -------------------------
data = generate_data()
data.to_csv("data/employee_data.csv", index=False)

# -------------------------
# 2. PREPROCESS
# -------------------------
data = preprocess_data(data)

X = data.drop("performance", axis=1)
y = data["performance"]

# -------------------------
# 3. TRAIN TEST SPLIT
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 4. TRAIN MODEL
# -------------------------
model = train_model(X_train, y_train)

# Save model
joblib.dump(model, "models/model.pkl")

# -------------------------
# 5. PREDICT
# -------------------------
y_pred = model.predict(X_test)

# -------------------------
# 6. EVALUATE
# -------------------------
evaluate_model(y_test, y_pred)

# -------------------------
# 7. FEATURE IMPORTANCE
# -------------------------
importances = model.feature_importances_
features = X.columns

plt.figure()
plt.barh(features, importances)
plt.title("Feature Importance")
plt.savefig("images/feature_importance.png")
plt.show()

print("✅ Project executed successfully!")