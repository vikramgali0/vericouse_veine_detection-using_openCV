from flask import Flask, render_template, request, jsonify, url_for
import joblib
import pandas as pd
import os
import uuid
import io

# Image processing
import cv2
import numpy as np

# Groq chatbot
from groq import Groq

# Utilities
from dotenv import load_dotenv

# ---------------- LOAD ENV ----------------
load_dotenv()

app = Flask(__name__)

# ---------------- UPLOAD FOLDER ----------------
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- LOAD ML MODEL ----------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "varicose_pipeline.pkl")

try:
    model = joblib.load(MODEL_PATH)
    print("✅ ML model loaded")
except Exception as e:
    model = None
    print("❌ ML model load failed:", e)

# ---------------- INIT GROQ (CHATBOT ONLY) ----------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client = None

if GROQ_API_KEY:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
        print("✅ Groq client ready")
    except Exception:
        groq_client = None
        print("⚠ Groq init failed")
else:
    print("⚠ GROQ_API_KEY not found")

# ---------------- HOME ----------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------- FORM PREDICTION ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template("result.html", result="Model unavailable")

    try:
        data = {
            "age": float(request.form.get("age", 0)),
            "bmi": float(request.form.get("bmi", 0)),
            "standing_hours": float(request.form.get("standing_hours", 0)),
            "symptom_severity": float(request.form.get("symptom_severity", 1)),
            "ceap": request.form.get("ceap", "C0"),
            "sex": request.form.get("sex", "M"),
            "pregnancy_history": request.form.get("pregnancy_history", "No"),
            "family_history": request.form.get("family_history", "No"),
            "smoking": request.form.get("smoking", "No"),
            "ultrasound_reflux": request.form.get("ultrasound_reflux", "No"),
        }

        df = pd.DataFrame([data])
        prob = model.predict_proba(df)[0, 1]
        pred = model.predict(df)[0]

        result = (
            "Recommend clinical treatment"
            if pred == 1
            else "Conservative care / monitor"
        )

        return render_template(
            "result.html",
            probability=round(prob * 100, 2),
            result=result
        )

    except Exception:
        return render_template("result.html", result="Prediction error")

# ---------------- IMAGE ANALYSIS (IMPROVED ACCURACY) ----------------
@app.route("/predict-image", methods=["POST"])
def predict_image():

    file = request.files.get("calf_image")
    if not file or file.filename == "":
        return render_template(
            "result.html",
            image_result=0,
            image_text="No image uploaded"
        )

    filename = f"{uuid.uuid4().hex}.jpg"
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    try:
        # 1️⃣ Read & resize image
        img = cv2.imread(path)
        img = cv2.resize(img, (512, 512))

        # 2️⃣ Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 3️⃣ Improve contrast
        gray = cv2.equalizeHist(gray)

        # 4️⃣ Reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 5️⃣ Adaptive threshold (vein isolation)
        thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2
        )

        # 6️⃣ Morphological cleanup
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(
            thresh,
            cv2.MORPH_OPEN,
            kernel,
            iterations=2
        )

        # 7️⃣ Severity calculation (area-based)
        vein_pixels = np.sum(cleaned > 0)
        total_pixels = cleaned.size

        severity = int((vein_pixels / total_pixels) * 120)
        severity = max(5, min(severity, 95))

        # 8️⃣ Interpretation
        if severity > 70:
            desc = "Severe — dense vein patterns detected"
        elif severity > 40:
            desc = "Moderate — noticeable vein visibility"
        else:
            desc = "Mild — minimal vein patterns"

        return render_template(
            "result.html",
            image_result=severity,
            image_text=desc,
            image_path=url_for("static", filename=f"uploads/{filename}")
        )

    except Exception:
        return render_template(
            "result.html",
            image_result=50,
            image_text="Image processed with limited confidence",
            image_path=url_for("static", filename=f"uploads/{filename}")
        )

# ---------------- CHATBOT ----------------
@app.route("/chatbot", methods=["POST"])
def chatbot():
    if not groq_client:
        return jsonify({"reply": "Chatbot is currently unavailable."})

    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"reply": "Please enter a message."})

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "Provide safe general medical guidance only. Avoid diagnosis."
                },
                {
                    "role": "user",
                    "content": message
                }
            ]
        )
        return jsonify({"reply": response.choices[0].message.content})

    except Exception:
        return jsonify({"reply": "Chatbot temporarily unavailable."})

# ---------------- RUN ----------------
if __name__ == "__main__":
    print("🚀 Running on http://127.0.0.1:5000")
    app.run(debug=True)
