import pandas as pd

from flaml import AutoML

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv(
    "../dataset/ev_battery_health_data.csv"
)

# Features
X = df.drop(
    "battery_health_%",
    axis=1
)

# Target
y = df["battery_health_%"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create AutoML object
automl = AutoML()

# Settings
settings = {

    "time_budget": 60,

    "metric": 'mae',

    "task": 'regression'
}

# Train automatically
automl.fit(
    X_train=X_train,
    y_train=y_train,
    **settings
)

# Predict
y_pred = automl.predict(X_test)

# Calculate error
mae = mean_absolute_error(
    y_test,
    y_pred
)

# Results
print("\nBest Model:\n")
print(automl.model)

print("\nMean Absolute Error:\n")
print(mae)