import pickle
import os
import pandas as pd
import uuid
from flask import Flask, render_template, request, session, redirect

from image_model import predict_image
from symptom_mapper import extract_symptoms
from severity_checker import check_emergency

app = Flask(__name__)
app.secret_key = "secret123"

# ---------------- LOAD MODEL ----------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
model_path = os.path.join(BASE_DIR, "models")

model = pickle.load(open(os.path.join(model_path, "disease_model.pkl"), "rb"))
symptoms_list = pickle.load(open(os.path.join(model_path, "symptoms_list.pkl"), "rb"))

# ---------------- LOAD DATA (FIXED) ----------------
data_dir = os.path.join(os.path.dirname(__file__), "data")
csv_path = os.path.join(data_dir, "advanced_symptoms_dataset.csv")

# ✅ CORRECT CSV LOADING
df = pd.read_csv(csv_path)

# ✅ FORCE COLUMN NAMES (SAFE)
df.columns = ["disease", "symptoms", "description", "precautions", "remedies"]

# ✅ CLEAN DATA
df["disease_clean"] = df["disease"].astype(str).str.strip().str.lower()
df["symptoms"] = df["symptoms"].astype(str).str.lower()

print("✅ CSV Loaded Successfully")

# =========================
# 🔥 IMPROVED MATCHING (VERY IMPORTANT)
# =========================
def match_disease_from_symptoms(user_symptoms):
    best_match = None
    best_score = 0

    for _, row in df.iterrows():
        disease_symptoms = row["symptoms"].split(",")

        match_count = len(set(user_symptoms) & set(disease_symptoms))
        total = len(disease_symptoms)

        score = match_count / total if total > 0 else 0

        if score > best_score:
            best_score = score
            best_match = row

    if best_match is None:
        return None, 0

    return best_match, best_score


# =========================
# ROUTES
# =========================
@app.route("/")
def splash():
    return render_template("splash.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        session["name"] = request.form["name"]
        return redirect("/chat")
    return render_template("login.html")

@app.route("/chat", methods=["GET", "POST"])
def chat():

    if "name" not in session:
        return redirect("/login")

    session.setdefault("chat", [])
    session.setdefault("memory", [])

    if not session["chat"]:
        session["chat"].append({
            "role": "bot",
            "text": f"Hi {session['name']} 😊 Tell me your symptoms."
        })

    if request.method == "POST":

        user_input = request.form.get("symptoms", "").lower().strip()
        image = request.files.get("file")

        user_msg = {"role": "user", "text": user_input}
        image_prediction = None

        # 📷 IMAGE INPUT
        if image and image.filename != "":
            upload_folder = os.path.join(os.path.dirname(__file__), "static")
            os.makedirs(upload_folder, exist_ok=True)

            filename = str(uuid.uuid4()) + ".jpg"
            path = os.path.join(upload_folder, filename)
            image.save(path)

            user_msg["image"] = filename

            disease_img, conf_img = predict_image(path)
            image_prediction = (disease_img.lower(), conf_img)

        session["chat"].append(user_msg)

        # 🚨 EMERGENCY CHECK
        if user_input and check_emergency(user_input):
            session["chat"].append({
                "role": "bot",
                "text": "🚨 Serious condition detected! Visit hospital immediately."
            })
            return render_template("index.html", chat=session["chat"])

        # 🧠 EXTRACT SYMPTOMS
        symptoms = extract_symptoms(user_input)

        print("Extracted:", symptoms)

        if not symptoms:
            session["chat"].append({
                "role": "bot",
                "text": "Please describe symptoms clearly."
            })
            return render_template("index.html", chat=session["chat"])

        # 🔥 NEW LOGIC (REPLACES MODEL)
        match, score = match_disease_from_symptoms(symptoms)

        if match is None:
            response = "No matching disease found. Please consult a doctor."
        else:
            disease = match["disease"]
            desc = match["description"]
            prec = match["precautions"]
            rem = match["remedies"]

            response = f"Final Prediction: {disease} ({score*100:.2f}%)\n\n"
            response += f"📖 Description:\n{desc}\n\n"
            response += f"🛡️ Precautions:\n{prec}\n\n"
            response += f"💊 Remedies:\n{rem}"

        # 🔥 IMAGE PRIORITY
        if image_prediction:
            d_img, c_img = image_prediction
            response += f"\n\n📷 Image Prediction: {d_img} ({c_img*100:.2f}%)"

        session["chat"].append({"role": "bot", "text": response})

    return render_template("index.html", chat=session["chat"])


# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)