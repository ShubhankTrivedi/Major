import json
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data" / "eye_disease_knowledge.json"

with open(DATA_PATH, "r", encoding="utf-8") as f:
    EYE_DB = json.load(f)

DEFAULT_GUIDE = {
    "overview": "This eye finding needs professional review.",
    "immediate_steps": [
        "Arrange ophthalmology consultation.",
        "Seek urgent care if vision worsens suddenly.",
    ],
    "home_care": [
        "Control blood sugar and blood pressure.",
        "Follow routine diabetes and eye-care advice.",
    ],
    "when_to_see_doctor": [
        "Book specialist review soon.",
    ],
    "emergency_signs": [
        "Sudden vision loss, severe pain, flashes, or many floaters need emergency care.",
    ],
}


def get_eye_guide(disease_name: str) -> dict:
    return EYE_DB.get(disease_name, DEFAULT_GUIDE)
