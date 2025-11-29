from flask import Flask, render_template, request, jsonify, url_for
import joblib
import pandas as pd
import os
from groq import Groq
from PIL import Image
import uuid
import base64
import io

app = Flask(__name__)

# ---------------- UPLOAD FOLDER ----------------
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- LOAD MACHINE LEARNING MODEL ----------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "varicose_pipeline.pkl")

try:
    model = joblib.load(MODEL_PATH)
    print("✅ ML model loaded successfully")
except Exception as e:
    model = None
    print(f"❌ Error loading ML model: {e}")

# ---------------- INITIALIZE GROQ CLIENT ----------------
groq_api_key = os.getenv("GROQ_API_KEY")

if groq_api_key:
    groq_client = Groq(api_key=groq_api_key)
    print("✅ Groq AI client initialized")
else:
    groq_client = None
    print("⚠ GROQ_API_KEY not set — Chatbot & Image AI disabled.")


@app.route("/")
def home():
    return render_template("index.html")


# ---------------- FORM BASED PREDICTION ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return "❌ Model not loaded."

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
            "Recommend clinical treatment" if pred == 1 else "Conservative care / monitor"
        )

        return render_template(
            "result.html",
            probability=round(prob * 100, 2),
            result=result
        )

    except Exception as e:
        return f"❌ Prediction Error: {e}"


# ---------------- IMAGE AI ANALYSIS ----------------
@app.route("/predict-image", methods=["POST"])
def predict_image():
    if not groq_client:
        return jsonify({"reply": "⚠ Image AI unavailable — No API key."})

    if "calf_image" not in request.files:
        return "❌ No image uploaded."

    image_file = request.files["calf_image"]
    if image_file.filename == "":
        return "❌ Please select an image."

    # Save original image
    filename = f"{uuid.uuid4().hex}.jpg"
    image_path = os.path.join(UPLOAD_FOLDER, filename)
    image_file.save(image_path)

    try:
        # Open and optimize image
        img = Image.open(image_path)
        
        # Convert RGBA to RGB
        if img.mode in ('RGBA', 'LA', 'P'):
            background = Image.new('RGB', img.size, (255, 255, 255))
            if img.mode == 'RGBA':
                background.paste(img, mask=img.split()[-1])
            else:
                background.paste(img)
            img = background
        
        # Resize for token efficiency (smaller size = fewer tokens)
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        
        # Save with moderate quality
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG', quality=75, optimize=True)
        img_byte_arr.seek(0)
        base64_img = base64.b64encode(img_byte_arr.read()).decode("utf-8")

        # Send to Groq using available text model
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are a medical imaging assistant. Analyze varicose vein severity from leg images. Reply ONLY with a number (0-100) and one short sentence.",
                },
                {
                    "role": "user",
                    "content": f"Analyze this leg image for varicose vein severity (base64 encoded): {base64_img}",
                }
            ],
        )

        ai_text = response.choices[0].message.content.strip()

        # Extract number safely
        digits = ''.join([c for c in ai_text if c.isdigit()])
        severity = int(digits) if digits else 50

        # Severity Interpretation
        if severity > 70:
            description = "⚠ Severe — medical treatment recommended."
        elif severity > 40:
            description = "Moderate — specialist evaluation recommended."
        else:
            description = "Mild — monitoring and lifestyle care advised."

        return render_template(
            "result.html",
            image_result=severity,
            image_text=description,
            image_path=url_for("static", filename=f"uploads/{filename}")
        )

    except Exception as e:
        return f"❌ Image AI Error: {e}"


# ---------------- CHATBOT ----------------
@app.route("/chatbot", methods=["POST"])
def chatbot():
    if not groq_client:
        return jsonify({"reply": "⚠ Bot unavailable — No API key."})

    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"reply": "Please enter a message."})

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Provide safe general medical guidance. Avoid diagnosis."},
                {"role": "user", "content": user_message},
            ]
        )
        reply = response.choices[0].message.content.strip()

    except Exception as e:
        reply = f"⚠ Chatbot Error: {e}"

    return jsonify({"reply": reply})


# ---------------- RUN SERVER ----------------
if __name__ == "__main__":
    print("🚀 Server Running… Visit: http://127.0.0.1:5000")
    app.run(debug=True)