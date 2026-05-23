from __future__ import annotations

from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.card_data import clean_sequence


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"

app = FastAPI(title="CARD Resistance Classifier")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
model = None


class PredictionRequest(BaseModel):
    sequence: str


class PredictionResponse(BaseModel):
    label: str
    sequence_length: int
    probabilities: dict[str, float] | None = None


@app.on_event("startup")
def load_model() -> None:
    global model
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, bool]:
    return {"model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not trained yet.")

    sequence = clean_sequence(payload.sequence)
    if not sequence:
        raise HTTPException(status_code=400, detail="Sequence is empty or invalid.")

    label = str(model.predict([sequence])[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        classes = model.classes_
        values = model.predict_proba([sequence])[0]
        probabilities = {
            str(class_name): float(probability)
            for class_name, probability in zip(classes, values)
        }

    return PredictionResponse(
        label=label,
        sequence_length=len(sequence),
        probabilities=probabilities,
    )
