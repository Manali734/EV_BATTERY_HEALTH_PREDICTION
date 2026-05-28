import pandas as pd

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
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

# Start MLflow tracking
with mlflow.start_run():

    # Create model
    model = RandomForestRegressor(
        n_estimators=100
    )

    # Train model
    model.fit(
        X_train,
        y_train
    )

    # Predict
    y_pred = model.predict(
        X_test
    )

    # Calculate MAE
    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    # Log parameter
    mlflow.log_param(
        "n_estimators",
        100
    )

    # Log metric
    mlflow.log_metric(
        "MAE",
        mae
    )

    # Save model
    mlflow.sklearn.log_model(
        model,
        "ev_battery_model"
    )

    print("\nMLflow Tracking Completed")
    print("\nMean Absolute Error:")
    print(mae)