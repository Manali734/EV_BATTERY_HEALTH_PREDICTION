from fastapi import FastAPI
from pydantic import BaseModel

import numpy as np
import joblib

# Create FastAPI app
app = FastAPI()

# Load ML model
model = joblib.load("model.pkl")

# Input schema
class EVBatteryInput(BaseModel):

    total_distance_km: float
    average_trip_speed_kmph: float
    ambient_temperature_C: float
    trip_duration_min: float
    charging_cycles: float
    fast_charging_ratio: float
    average_battery_temperature_C: float

# Home route
@app.get("/")

def home():

    return {
        "message": "EV Battery Health FastAPI Running"
    }

# Prediction route
@app.post("/predict")

def predict(data: EVBatteryInput):

    input_data = np.array([[
        data.total_distance_km,
        data.average_trip_speed_kmph,
        data.ambient_temperature_C,
        data.trip_duration_min,
        data.charging_cycles,
        data.fast_charging_ratio,
        data.average_battery_temperature_C
    ]])

    # Predict
    prediction = model.predict(input_data)[0]

    return {

        "Predicted Battery Health":
        round(float(prediction), 2)

    }