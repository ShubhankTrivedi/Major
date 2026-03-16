import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models, transforms

MODEL_PATH = Path(__file__).resolve().parent / "skin_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL_MAP = {
    0: "akiec",
    1: "bcc",
    2: "bkl",
    3: "df",
    4: "mel",
    5: "nv",
    6: "vasc",
}

DX_TO_NAME = {
    "mel": "Melanoma",
    "nv": "Melanocytic Nevus",
    "bcc": "Basal Cell Carcinoma",
    "akiec": "Actinic Keratosis",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "vasc": "Vascular Lesion",
}

HIGH_RISK_DISEASES = {"Melanoma", "Basal Cell Carcinoma", "Actinic Keratosis"}

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
)


def _load_model() -> nn.Module:
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

    # Support both full-model checkpoints and plain state_dict files.
    if isinstance(checkpoint, nn.Module):
        model = checkpoint
    else:
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(1280, 7)
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()
    return model


MODEL = _load_model()


def _risk_level(confidence: float, disease_name: str) -> str:
    if disease_name in HIGH_RISK_DISEASES and confidence >= 60:
        return "High"
    if confidence >= 80:
        return "Medium"
    return "Low"


def predict_skin(image: Image.Image) -> dict:
    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = MODEL(tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0)

    top_probabilities, top_indices = torch.topk(probabilities, k=3)

    predictions = []
    for prob, idx in zip(top_probabilities.tolist(), top_indices.tolist()):
        code = LABEL_MAP[idx]
        predictions.append(
            {
                "disease": DX_TO_NAME[code],
                "confidence": round(prob * 100, 2),
            }
        )

    primary = predictions[0]
    return {
        "predicted_disease": primary["disease"],
        "confidence": primary["confidence"],
        "risk_level": _risk_level(primary["confidence"], primary["disease"]),
        "top_predictions": predictions,
        "predicted_class_index": top_indices[0].item(),
    }


def generate_gradcam_overlay(image: Image.Image, class_index: int | None = None) -> str:
    target_layer = MODEL.features[-1]
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _forward_hook(_module, _inputs, output):
        activations.append(output.detach())

    def _backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    forward_handle = target_layer.register_forward_hook(_forward_hook)
    backward_handle = target_layer.register_full_backward_hook(_backward_hook)

    try:
        input_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
        MODEL.zero_grad(set_to_none=True)
        logits = MODEL(input_tensor)

        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())

        score = logits[0, class_index]
        score.backward()

        if not activations or not gradients:
            return ""

        acts = activations[0][0]
        grads = gradients[0][0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * acts).sum(dim=0)
        cam = F.relu(cam)

        cam_min = cam.min()
        cam_max = cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        cam_np = cam.detach().cpu().numpy()

        orig = image.convert("RGB")
        cam_img = Image.fromarray((cam_np * 255).astype(np.uint8), mode="L")
        cam_img = cam_img.resize(orig.size, Image.Resampling.BILINEAR)
        cam_resized = np.array(cam_img).astype(np.float32) / 255.0

        heatmap = ImageOps.colorize(cam_img, black="#000000", white="#ff3b1f").convert("RGBA")
        alpha = (cam_resized * 180).astype(np.uint8)
        heatmap.putalpha(Image.fromarray(alpha, mode="L"))

        blended = Image.alpha_composite(orig.convert("RGBA"), heatmap)
        buffer = BytesIO()
        blended.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    finally:
        forward_handle.remove()
        backward_handle.remove()
