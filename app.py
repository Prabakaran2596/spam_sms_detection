"""Flask web interface for the Spam SMS Detection model.

Run:  python app.py   then open http://127.0.0.1:5000
"""
import json
import os

import joblib
from flask import Flask, jsonify, render_template, request

from src.preprocess import clean_text

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "models", "spam_model.joblib")
INFO_PATH = os.path.join(BASE, "models", "model_info.json")

if not os.path.exists(MODEL_PATH):
    raise SystemExit("Model not found. Run `python train.py` first.")

model = joblib.load(MODEL_PATH)
with open(INFO_PATH) as f:
    model_info = json.load(f)

app = Flask(__name__)

SAMPLES = [
    "Congratulations! You have won a FREE iPhone. Call 09061701461 now to claim your prize!",
    "URGENT! Your account will be suspended. Reply with your PIN to 87121 immediately.",
    "Hey, are we still meeting for lunch at 1pm today?",
    "Can you send me the project report before the meeting tomorrow?",
]


def predict(message: str) -> dict:
    cleaned = clean_text(message)
    proba = model.predict_proba([cleaned])[0]
    is_spam = proba[1] >= 0.5
    return {
        "message": message,
        "label": "SPAM" if is_spam else "HAM (Legitimate)",
        "is_spam": bool(is_spam),
        "confidence": round(float(max(proba)) * 100, 2),
        "spam_probability": round(float(proba[1]) * 100, 2),
        "cleaned_text": cleaned,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    if request.method == "POST":
        message = request.form.get("message", "").strip()
        if not message:
            error = "Please enter an SMS message."
        elif len(message) > 1000:
            error = "Message too long (max 1000 characters)."
        else:
            result = predict(message)
    return render_template("index.html", result=result, error=error,
                           samples=SAMPLES, info=model_info)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Field 'message' is required."}), 400
    return jsonify(predict(message))


if __name__ == "__main__":
    app.run(debug=True)
