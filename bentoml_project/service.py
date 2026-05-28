import bentoml
import numpy as np
import joblib

from typing import Dict

# Load trained model
model = joblib.load(
    "../fastapi_app/model.pkl"
)

# Create BentoML service
@bentoml.service
class EVBatteryService:

    @bentoml.api
    def predict(
        self,
        input_data: Dict
    ):

        data = np.array([[
            input_data["total_distance_km"],
            input_data["average_trip_speed_kmph"],
            input_data["ambient_temperature_C"],
            input_data["trip_duration_min"],
            input_data["charging_cycles"],
            input_data["fast_charging_ratio"],
            input_data["average_battery_temperature_C"]
        ]])

        prediction = model.predict(data)[0]

        return {

            "Predicted Battery Health":
            round(float(prediction), 2)

        }