import json
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data" / "disease_knowledge.json"

with open(DATA_PATH, "r", encoding="utf-8") as f:
    DISEASE_DB = json.load(f)

DEFAULT_GUIDE = {
    "overview": "This condition needs professional review to confirm diagnosis.",
    "immediate_steps": [
        "Keep the area clean and avoid scratching.",
        "Do not apply steroid or antibiotic creams without medical advice.",
    ],
    "home_care": [
        "Use mild fragrance-free moisturizer.",
        "Protect skin from direct sun using SPF 30+ sunscreen.",
    ],
    "when_to_see_doctor": [
        "Book a dermatology consultation within a few days.",
    ],
    "emergency_signs": [
        "Rapid swelling, fever, severe pain, or bleeding needs urgent care.",
    ],
}


def get_disease_guide(disease_name: str) -> dict:
    return DISEASE_DB.get(disease_name, DEFAULT_GUIDE)
