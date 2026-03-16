# HealthScan - Deep Learning Skin Disease Detection + Chatbot (Flask)

HealthScan is a full-stack Flask project that:
- Accepts skin image upload.
- Accepts eye fundus image upload.
- Runs deep-learning classification (EfficientNet-B0, 7 classes).
- Runs eye disease classification (ResNet-style, 5 classes from uploaded model).
- Generates Grad-CAM overlay to highlight image regions influencing prediction.
- Shows disease prediction, confidence, risk level, and guidance.
- Activates an interactive chatbot for next-step care suggestions.
- Suggests nearby doctors using OpenStreetMap geocoding/search APIs.

## Supported skin classes
- Melanoma
- Melanocytic Nevus
- Basal Cell Carcinoma
- Actinic Keratosis
- Benign Keratosis
- Dermatofibroma
- Vascular Lesion

## Supported eye classes
- Bulging_Eyes
- Cataracts
- Crossed_Eyes
- Glaucoma
- Uveitis

## Verified dataset source
This project is designed for **HAM10000** from official/verified sources:
- ISIC archive publication page: https://www.isic-archive.com
- Harvard Dataverse mirror (HAM10000): https://dataverse.harvard.edu/dataverse/HAM10000
- Kaggle mirror (popular copy): https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

Yes, you need to download the dataset locally if you want to retrain the model.

## Project structure
- `backend/main.py`: Flask app routes and API endpoints
- `backend/skin_model.py`: model loading and inference
- `backend/train_model.py`: model training script
- `backend/chatbot.py`: rule-based interactive care assistant
- `backend/doctor_finder.py`: nearby doctor lookup
- `backend/templates/index.html`: frontend page served by Flask
- `backend/static/*`: JS/CSS assets
- `backend/data/disease_knowledge.json`: care/remedy guidance base
- `backend/requirements.txt`: runtime dependencies
- `backend/requirements-train.txt`: optional training dependencies

## Setup
Use **Python 3.11 or 3.12** for best package compatibility.

1. Create virtual environment and install runtime dependencies:
```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Make sure `skin_model.pth` exists in `backend/` for inference.

3. Run app:
```bash
export GEMINI_API_KEY="your_google_gemini_api_key"
python main.py
```

4. Open:
- http://127.0.0.1:5000

## Retrain model (optional)
Install optional training dependencies:
```bash
pip install -r requirements-train.txt
```

After downloading HAM10000, collect all image `.jpg` files into one folder.

Example:
```bash
python train_model.py \
  --metadata-csv /path/to/HAM10000_metadata.csv \
  --images-dir /path/to/all_images \
  --output-model skin_model.pth \
  --epochs 10
```

## API endpoints
- `POST /api/predict` -> upload `file` (image)
- `POST /api/predict/eye` -> upload `file` (fundus image)
- `POST /api/chat` -> JSON `{ "message": "..." }` (uses persistent session context from analysis + location)
- `GET /api/doctors?city=Austin&state=TX&radius_km=10`

## Chatbot stack
- Uses LangChain + Google Gemini (`langchain-google-genai`).
- Stores persistent per-session context for:
  - Last skin analysis output (predicted disease, confidence, risk, top classes)
  - Last searched location and nearby doctor names
  - Ongoing chat history

## Important medical disclaimer
This tool is for educational and preliminary screening use only. It is not a medical diagnosis system. Always consult a licensed dermatologist.
