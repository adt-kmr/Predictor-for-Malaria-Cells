from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import tensorflow as tf
import numpy as np
import cv2
import uvicorn
import io
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.mc_dropout import mc_dropout_predict, get_triage_zone, classify_prediction

app = FastAPI(title="Malaria Detection API")

# Try to load model
MODEL_PATH = 'models/best_model.h5'
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except:
    model = None

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return JSONResponse({"error": "Model not loaded"}, status_code=500)
    
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    img_resized = cv2.resize(image, (64, 64))
    img_array = img_resized / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    
    # 20 passes for speed in API
    mean_pred, uncertainty = mc_dropout_predict(model, img_batch, n_passes=20)
    
    pred_label, conf = classify_prediction(mean_pred[0])
    zone, action, uncert_lvl = get_triage_zone(float(uncertainty[0]))
    
    return JSONResponse({
        "filename": file.filename,
        "prediction": pred_label.split()[0].title(),
        "confidence": float(conf),
        "uncertainty": float(uncertainty[0]),
        "uncertainty_level": uncert_lvl,
        "triage_zone": zone,
        "triage_action": action,
        "model_version": "v1.0-cnn-mcdropout"
    })

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/")
async def root():
    return {"message": "Malaria Detection API", "docs": "/docs"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
