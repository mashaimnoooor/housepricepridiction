from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(model_path)

@app.route("/")
def home():
    return "House Price Prediction API is Running!"

@app.route("/predict", methods=["GET"])
def predict():
    try:
        area = float(request.args.get("area"))
        bedrooms = float(request.args.get("bedrooms"))

        features = np.array([[area, bedrooms]])
        price = model.predict(features)[0]

        return jsonify({"predicted_price": round(price, 2)})

    except:
        return jsonify({"error": "Please provide area and bedrooms. Example: /predict?area=1200&bedrooms=3"})

if __name__ == "__main__":
    app.run(debug=True)
