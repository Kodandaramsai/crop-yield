from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model_data = joblib.load("rf_model.joblib")
model = model_data["model"]
columns = model_data["columns"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    crop = request.form["crop"]
    avg_temp = float(request.form["avg_temp"])
    cum_rainfall = float(request.form["cum_rainfall"])
    humidity = float(request.form["humidity"])
    soil_ph = float(request.form["soil_ph"])
    NDVI_mean = float(request.form["NDVI_mean"])

    input_data = {
        "avg_temp": avg_temp,
        "cum_rainfall": cum_rainfall,
        "humidity": humidity,
        "soil_ph": soil_ph,
        "NDVI_mean": NDVI_mean,
        "crop_rice": 0,
        "crop_wheat": 0,
        "crop_maize": 0
    }
    if f"crop_{crop}" in input_data:
        input_data[f"crop_{crop}"] = 1

    X = pd.DataFrame([input_data])
    for col in columns:
        if col not in X.columns:
            X[col] = 0
    X = X[columns]

    prediction = model.predict(X)[0]
    return render_template("index.html", result=round(prediction, 2))

if __name__ == "__main__":
    app.run(debug=True)
#s/DELL/OneDrive/Desktop/crop yelding/.venv/Scripts/Activate.ps1".