import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv(
    "dataset/ev_battery_health_data.csv"
)

# Show all column names
print("\nDataset Columns:\n")
print(df.columns)

# Features
X = df.drop("battery_health_%", axis=1)

# Target
y = df["battery_health_%"]

# Show feature names used for training
print("\nFeatures Used For Training:\n")
print(X.columns)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
mae = mean_absolute_error(y_test, y_pred)

print("\nMean Absolute Error:", mae)

# Save model for FastAPI
joblib.dump(
    model,
    "fastapi_app/model.pkl"
)

# Save model for Flask
joblib.dump(
    model,
    "flask_app/model.pkl"
)

print("\nModel Saved Successfully")