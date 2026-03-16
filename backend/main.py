import os
from copy import deepcopy
from io import BytesIO
from uuid import uuid4

from flask import Flask, jsonify, render_template, request, session
from PIL import Image, UnidentifiedImageError
try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

from chatbot import SkinCareChatbot
from doctor_finder import find_nearby_dermatologists
from disease_guide import get_disease_guide
from eye_guide import get_eye_guide
from eye_model import generate_eye_gradcam_overlay, predict_eye
from skin_model import generate_gradcam_overlay, predict_skin

if load_dotenv is not None:
    load_dotenv()

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.getenv("FLASK_SECRET_KEY", "healthscan-dev-secret-change-me")
chatbot = SkinCareChatbot()
CHAT_CONTEXTS: dict[str, dict] = {}


def _get_session_id() -> str:
    sid = session.get("session_id")
    if not sid:
        sid = str(uuid4())
        session["session_id"] = sid
    return sid


def _get_context() -> dict:
    sid = _get_session_id()
    if sid not in CHAT_CONTEXTS:
        CHAT_CONTEXTS[sid] = {
            "analysis": {},
            "location": {},
            "history": [],
            "last_doctors": [],
        }
    return CHAT_CONTEXTS[sid]


@app.route("/")
def index():
    _get_session_id()
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict_skin_api():
    if "file" not in request.files:
        return jsonify({"error": "No image file was uploaded."}), 400

    file = request.files["file"]
    if not file or file.filename.strip() == "":
        return jsonify({"error": "Please select an image to analyze."}), 400

    try:
        image = Image.open(BytesIO(file.read())).convert("RGB")
    except UnidentifiedImageError:
        return jsonify({"error": "The uploaded file is not a valid image."}), 400

    prediction = predict_skin(image)
    prediction["modality"] = "skin"
    gradcam_overlay = generate_gradcam_overlay(
        image=image,
        class_index=prediction.get("predicted_class_index"),
    )
    disease = prediction["predicted_disease"]
    disease_guide = get_disease_guide(disease)
    context = _get_context()
    context["analysis"] = deepcopy(prediction)

    return jsonify(
        {
            "prediction": prediction,
            "scan_type": "skin",
            "gradcam_overlay": gradcam_overlay,
            "guide": disease_guide,
            "disclaimer": (
                "AI screening is not a medical diagnosis. Please consult a licensed dermatologist "
                "for confirmation and treatment."
            ),
        }
    )


@app.route("/api/predict/eye", methods=["POST"])
def predict_eye_api():
    if "file" not in request.files:
        return jsonify({"error": "No eye image file was uploaded."}), 400

    file = request.files["file"]
    if not file or file.filename.strip() == "":
        return jsonify({"error": "Please select an eye image to analyze."}), 400

    try:
        image = Image.open(BytesIO(file.read())).convert("RGB")
    except UnidentifiedImageError:
        return jsonify({"error": "The uploaded file is not a valid image."}), 400

    prediction = predict_eye(image)
    gradcam_overlay = generate_eye_gradcam_overlay(
        image=image,
        class_index=prediction.get("predicted_class_index"),
    )
    disease = prediction["predicted_disease"]
    disease_guide = get_eye_guide(disease)
    context = _get_context()
    context["analysis"] = deepcopy(prediction)

    return jsonify(
        {
            "prediction": prediction,
            "scan_type": "eye",
            "gradcam_overlay": gradcam_overlay,
            "guide": disease_guide,
            "disclaimer": (
                "AI eye screening is not a diagnosis. Please consult a licensed ophthalmologist "
                "for confirmation and treatment."
            ),
        }
    )


@app.route("/api/chat", methods=["POST"])
def chat_api():
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()

    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    context = _get_context()
    context["history"].append({"role": "user", "content": message})
    bot_reply = chatbot.reply(user_message=message, context=context)
    context["history"].append({"role": "assistant", "content": bot_reply})

    if len(context["history"]) > 50:
        context["history"] = context["history"][-50:]

    return jsonify({"reply": bot_reply})


@app.route("/api/doctors", methods=["GET"])
def doctors_api():
    city = (request.args.get("city") or "").strip()
    state = (request.args.get("state") or "").strip()
    latitude = request.args.get("lat", type=float)
    longitude = request.args.get("lon", type=float)
    radius_km = request.args.get("radius_km", default=10, type=float)

    doctors = find_nearby_dermatologists(
        city=city,
        state=state,
        latitude=latitude,
        longitude=longitude,
        radius_km=radius_km,
    )
    context = _get_context()
    context["location"] = {
        "city": city,
        "state": state,
        "latitude": latitude,
        "longitude": longitude,
        "radius_km": radius_km,
    }
    context["last_doctors"] = [d["name"] for d in doctors[:8]]

    return jsonify({"doctors": doctors})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
