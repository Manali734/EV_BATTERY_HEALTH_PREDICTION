from flask import Flask, render_template, request

import numpy as np
import joblib
import mysql.connector

# Create Flask app
app = Flask(__name__)

# Load ML model
model = joblib.load("model.pkl")

# MySQL connection
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="root",
    database="ev_battery_project"
)

cursor = db.cursor()

# Home Page
@app.route('/')

def home():

    return render_template("index.html")

# Prediction Route
@app.route('/predict', methods=['POST'])

def predict():

    # Get form values

    total_distance_km = float(
        request.form['total_distance_km']
    )

    average_trip_speed_kmph = float(
        request.form['average_trip_speed_kmph']
    )

    ambient_temperature_C = float(
        request.form['ambient_temperature_C']
    )

    trip_duration_min = float(
        request.form['trip_duration_min']
    )

    charging_cycles = float(
        request.form['charging_cycles']
    )

    fast_charging_ratio = float(
        request.form['fast_charging_ratio']
    )

    average_battery_temperature_C = float(
        request.form['average_battery_temperature_C']
    )

    # Prepare data for prediction
    data = np.array([[
        total_distance_km,
        average_trip_speed_kmph,
        ambient_temperature_C,
        trip_duration_min,
        charging_cycles,
        fast_charging_ratio,
        average_battery_temperature_C
    ]])

    # Predict battery health
    prediction = model.predict(data)[0]

    # Store in MySQL
    query = """
    INSERT INTO battery_predictions
    (
        total_distance,
        charging_cycles,
        temperature,
        charging_ratio,
        predicted_health
    )

    VALUES (%s,%s,%s,%s,%s)
    """

    values = (
        total_distance_km,
        charging_cycles,
        average_battery_temperature_C,
        fast_charging_ratio,
        float(prediction)
    )

    cursor.execute(query, values)

    db.commit()

    # Show result
    return f"""

    <h1>
        Predicted Battery Health:
        {round(prediction, 2)}%
    </h1>

    """

# Run Flask App
if __name__ == '__main__':

    app.run(debug=True)