"""API FastAPI : expose le modèle. Outil d'aide à l'analyse, PAS une décision automatique."""
import json, os
from functools import lru_cache
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .data import CAT, NUM

DISCLAIMER = ("Indicateur d'aide à l'accompagnement, à interpréter par un humain. "
              "Ne constitue pas une décision automatique concernant l'étudiant.")
app = FastAPI(title="EduAccess API", version="1.0.0")


def model_dir() -> Path:
    return Path(os.getenv("MODEL_DIR", "models"))


@lru_cache(maxsize=1)
def get_model():
    """Modèle du registre MLflow si MODEL_URI est défini (ex. models:/eduaccess-risk-model@champion),
    sinon fichier local models/model.joblib (sortie de l'étape DVC « train »)."""
    uri = os.getenv("MODEL_URI")
    if uri:
        import mlflow.sklearn
        return mlflow.sklearn.load_model(uri)
    f = model_dir() / "model.joblib"
    if not f.exists():
        raise HTTPException(503, "Modèle non entraîné : lancez `dvc repro` ou `python -m eduaccess.train`.")
    return joblib.load(f)


class Student(BaseModel):
    num_of_prev_attempts: int = Field(0, ge=0, le=10)
    studied_credits: int = Field(60, ge=0, le=700)
    total_clicks: float = Field(0, ge=0)
    active_days: int = Field(0, ge=0, le=365)
    avg_score: float | None = Field(None, ge=0, le=100)
    n_assessments: int = Field(0, ge=0)
    gender: str = "F"
    region: str = "London Region"
    highest_education: str = "A Level or Equivalent"
    imd_band: str | None = None
    age_band: str = "0-35"
    disability: str = "N"


@app.get("/health")
def health():
    return {"status": "ok", "model_source": os.getenv("MODEL_URI") or "models/model.joblib",
            "model_available": bool(os.getenv("MODEL_URI")) or (model_dir() / "model.joblib").exists()}


@app.get("/metrics")
def metrics():
    f = model_dir() / "metrics.json"
    if not f.exists():
        raise HTTPException(503, "Modèle non entraîné : lancez `dvc repro`.")
    return json.loads(f.read_text())


@app.post("/predict")
def predict(s: Student):
    row = pd.DataFrame([s.model_dump()])[NUM + CAT]
    p = float(get_model().predict_proba(row)[0, 1])
    level = "élevé" if p >= 0.7 else "modéré" if p >= 0.4 else "faible"
    return {"at_risk_probability": round(p, 4), "at_risk": p >= 0.5,
            "risk_level": level, "disclaimer": DISCLAIMER}
