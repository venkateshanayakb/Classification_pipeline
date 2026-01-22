from fastapi import FastAPI, HTTPException
import pandas as pd
import joblib
from datetime import datetime

from Schema import PatientFeatures, PredictionResponse
from firebase_config import db

app = FastAPI(title="Classification Prediction API")

# Load trained model
try:
    model = joblib.load("model.joblib")
    model_loaded = True
except Exception as e:
    model = None
    model_loaded = False
    print("❌ Model load failed:", e)


@app.get("/")
def root():
    return {"message": "Classification API running"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_loaded}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: PatientFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        input_data = features.model_dump()
        input_df = pd.DataFrame([input_data])

        pred_class = model.predict(input_df)[0]

        proba = model.predict_proba(input_df)[0]
        class_names = list(model.classes_)

        probabilities = {cls: float(p) for cls, p in zip(class_names, proba)}

        # ✅ Save to Firebase Firestore
        doc = {
            "input": input_data,
            "predicted_class": str(pred_class),
            "probabilities": probabilities,
            "created_at": datetime.utcnow().isoformat()
        }

        db.collection("predictions").add(doc)

        return {
            "predicted_class": str(pred_class),
            "probabilities": probabilities
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
