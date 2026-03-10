"""
app.py
------
FastAPI backend that serves the trained ML model.
Endpoint: POST /predict
"""

import re
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="AI Text Detector API", version="1.0.0")

# Allow all origins in dev; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# ── Load artifacts once at startup ───────────────────────────────────────────

try:
    model      = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
except FileNotFoundError:
    raise RuntimeError("model.pkl / vectorizer.pkl not found. Run train_model.py first.")


# ── Schema ────────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    prediction:     str
    ai_probability: float
    human_probability: float
    confidence:     str


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def confidence_label(prob: float) -> str:
    if prob >= 0.90:
        return "Very High"
    elif prob >= 0.75:
        return "High"
    elif prob >= 0.55:
        return "Moderate"
    else:
        return "Low"


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "message": "AI Text Detector API"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if len(req.text.strip()) < 20:
        raise HTTPException(status_code=400, detail="Text too short. Provide at least 20 characters.")

    cleaned = clean_text(req.text)
    vector  = vectorizer.transform([cleaned])
    probs   = model.predict_proba(vector)[0]   # [P(human), P(AI)]

    ai_prob    = float(np.round(probs[1], 4))
    human_prob = float(np.round(probs[0], 4))
    label      = "AI Generated" if ai_prob >= 0.5 else "Human Written"

    return PredictResponse(
        prediction=label,
        ai_probability=ai_prob,
        human_probability=human_prob,
        confidence=confidence_label(max(ai_prob, human_prob)),
    )
