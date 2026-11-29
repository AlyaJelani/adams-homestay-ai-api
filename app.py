from flask import Flask, request, jsonify
import joblib
import pandas as pd
from pathlib import Path

app = Flask(__name__)

# ------------------------------------------
# Locate the existing trained Decision Tree
# ------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

model = joblib.load(MODEL_PATH)


# ------------------------------------------
# Health check
# ------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "success": True,
        "message": "Adam's Homestay AI Recommendation API is running."
    })


# ------------------------------------------
# AI Room Recommendation
# ------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not data:
        return jsonify({
            "success": False,
            "error": "JSON input is required."
        }), 400

    required_fields = [
        "guest_count",
        "trip_purpose",
        "stay_duration",
        "bed_preference"
    ]

    for field in required_fields:
        if field not in data:
            return jsonify({
                "success": False,
                "error": f"Missing field: {field}"
            }), 400

    try:
        customer_data = pd.DataFrame([{
            "guest_count": int(data["guest_count"]),
            "trip_purpose": str(data["trip_purpose"]),
            "stay_duration": int(data["stay_duration"]),
            "bed_preference": str(data["bed_preference"])
        }])

        # Actual prediction using the trained ML model
        prediction = model.predict(customer_data)[0]

        return jsonify({
            "success": True,
            "recommended_room_type": str(prediction)
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ------------------------------------------
# Run API server
# ------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)