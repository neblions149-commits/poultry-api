"""
🐔 Poultry Disease Detection API — Windows Compatible
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
import io
import uvicorn

app = FastAPI(title="Poultry Disease Detection API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODEL_PATH   = "FINAL_MODEL_API.keras"
IMG_SIZE     = 300
CLASS_LABELS = ["Coccidiosis", "Healthy", "Newcastle_Disease", "Salmonella"]
CLASS_INFO = {
    "Coccidiosis":       {"severity": "high",     "description": "Parasitose intestinale.",          "action": "Traitement anticoccidien immédiat"},
    "Healthy":           {"severity": "none",     "description": "Aucun signe pathologique.",        "action": "Aucune action requise"},
    "Newcastle_Disease": {"severity": "critical", "description": "Maladie virale très contagieuse.", "action": "Isolement + vétérinaire urgent"},
    "Salmonella":        {"severity": "high",     "description": "Infection à Salmonella spp.",      "action": "Antibiothérapie + désinfection"},
}

_model = None

def get_model():
    global _model
    if _model is None:
        print("⏳ Chargement du modèle (première fois, patiente ~30s)...")
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Modèle chargé!")
    return _model

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    from tensorflow.keras.applications.efficientnet import preprocess_input
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.expand_dims(preprocess_input(np.array(img, dtype=np.float32)), axis=0)

@app.get("/")
def root():
    return {"message": "🐔 Poultry API running", "classes": CLASS_LABELS, "accuracy": "97.86%"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Image uniquement")
    tensor = preprocess_image(await file.read())
    preds  = get_model().predict(tensor, verbose=0)[0]
    idx    = int(np.argmax(preds))
    label  = CLASS_LABELS[idx]
    return {
        "prediction":        label,
        "confidence":        round(float(preds[idx]) * 100, 2),
        "all_probabilities": {CLASS_LABELS[i]: round(float(preds[i]) * 100, 2) for i in range(4)},
        "info":              CLASS_INFO[label]
    }

@app.post("/predict/base64")
async def predict_base64(data: dict):
    import base64
    tensor = preprocess_image(base64.b64decode(data.get("image", "")))
    preds  = get_model().predict(tensor, verbose=0)[0]
    idx    = int(np.argmax(preds))
    label  = CLASS_LABELS[idx]
    return {
        "prediction":        label,
        "confidence":        round(float(preds[idx]) * 100, 2),
        "all_probabilities": {CLASS_LABELS[i]: round(float(preds[i]) * 100, 2) for i in range(4)},
        "info":              CLASS_INFO[label]
    }

if __name__ == "__main__":
    # Windows: spawn method obligatoire pour TensorFlow
    import multiprocessing
    multiprocessing.freeze_support()
    uvicorn.run(app, host="0.0.0.0", port=8000)
