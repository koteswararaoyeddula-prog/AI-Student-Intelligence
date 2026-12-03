import os
import joblib
import numpy as np

from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = "models/student_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        "Model not found. Run: python train_model.py"
    )

model = joblib.load(MODEL_PATH)


def analyze_student(data):

    features = np.array([[
        data["attendance"],
        data["study_hours"],
        data["assignments"],
        data["previous_score"],
        data["sleep_hours"]
    ]])

    prediction = float(model.predict(features)[0])
    prediction = round(np.clip(prediction, 0, 100), 2)

    if prediction >= 75:
        risk = "Low"
    elif prediction >= 50:
        risk = "Medium"
    else:
        risk = "High"

    recommendations = []

    if data["attendance"] < 75:
        recommendations.append(
            "Improve attendance to at least 75%."
        )

    if data["study_hours"] < 3:
        recommendations.append(
            "Try following a consistent daily study schedule."
        )

    if data["assignments"] < 60:
        recommendations.append(
            "Focus on completing assignments on time."
        )

    if data["sleep_hours"] < 6:
        recommendations.append(
            "Maintain a healthier sleep schedule."
        )

    if data["previous_score"] < 50:
        recommendations.append(
            "Revise fundamental concepts and practice questions."
        )

    if not recommendations:
        recommendations.append(
            "Maintain your current learning routine."
        )

    return {
        "predicted_score": prediction,
        "risk": risk,
        "recommendations": recommendations
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True)

        if not data:
            return jsonify({"error": "Invalid input"}), 400

        fields = [
            "attendance",
            "study_hours",
            "assignments",
            "previous_score",
            "sleep_hours"
        ]

        values = {}

        for field in fields:
            value = float(data[field])

            if not np.isfinite(value):
                raise ValueError("Values must be finite")

            values[field] = value

        limits = {
            "attendance": (0, 100),
            "study_hours": (0, 24),
            "assignments": (0, 100),
            "previous_score": (0, 100),
            "sleep_hours": (0, 24)
        }

        for field, (minimum, maximum) in limits.items():
            if not minimum <= values[field] <= maximum:
                return jsonify({
                    "error": f"{field} is outside the allowed range"
                }), 400

        result = analyze_student(values)

        return jsonify(result)

    except (KeyError, TypeError, ValueError):
        return jsonify({
            "error": "Please provide valid numeric values."
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Unable to process prediction."
        }), 500


@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "application": "AI Student Intelligence"
    })


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
      )
