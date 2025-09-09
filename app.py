from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os
from openai import OpenAI

app = Flask(__name__)

# Load your ML model
model = joblib.load("varicose_pipeline.pkl")

# Initialize OpenAI client using environment variable
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY environment variable not set!")

client = OpenAI(api_key=openai_api_key)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect form inputs
        age = float(request.form.get("age", 0))
        bmi = float(request.form.get("bmi", 0))
        standing_hours = float(request.form.get("standing_hours", 0))
        symptom_severity = float(request.form.get("symptom_severity", 1))
        ceap = request.form.get("ceap", "C0")
        sex = request.form.get("sex", "M")
        pregnancy_history = request.form.get("pregnancy_history", "No")
        family_history = request.form.get("family_history", "No")
        smoking = request.form.get("smoking", "No")
        ultrasound_reflux = request.form.get("ultrasound_reflux", "No")

        # Create dataframe for model
        df = pd.DataFrame([{
            'age': age,
            'bmi': bmi,
            'standing_hours': standing_hours,
            'symptom_severity': symptom_severity,
            'ceap': ceap,
            'sex': sex,
            'pregnancy_history': pregnancy_history,
            'family_history': family_history,
            'smoking': smoking,
            'ultrasound_reflux': ultrasound_reflux
        }])

        # Prediction
        prob = model.predict_proba(df)[0, 1]
        pred = model.predict(df)[0]
        result_text = "Recommend clinical treatment" if pred == 1 else "Conservative care / monitor"

        return render_template("result.html",
                               probability=round(prob * 100, 2),
                               result=result_text)
    except Exception as e:
        return f"Error in prediction: {e}"

# -------------------- Chatbot --------------------
@app.route("/chatbot", methods=["POST"])
def chatbot():
    user_message = request.json.get("message", "")
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",  # or "gpt-3.5-turbo"
            messages=[
                {"role": "system", "content": "You are a helpful medical assistant. Provide general health information about varicose veins. Do not give diagnosis."},
                {"role": "user", "content": user_message}
            ],
            max_tokens=200
        )
        reply = response.choices[0].message.content.strip()
    except Exception as e:
        # Return friendly error message if API fails
        reply = f"Bot is temporarily unavailable: {e}"

    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(debug=True)
