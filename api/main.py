"""
HPDC Casting – FastAPI Prediction Backend  (with Diagnosis)
=============================================================
Endpoints:
  POST /predict_early   – ultra-early prediction + diagnosis
  POST /predict_full    – full model prediction + diagnosis
  POST /predict_both    – early first, then full (production flow)
  GET  /health          – system health check
"""

import os, time
import numpy  as np
import joblib

from fastapi            import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic           import BaseModel, Field
from typing             import Optional, List

from diagnosis import diagnose

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")

try:
    model_full     = joblib.load(os.path.join(MODEL_DIR, "model_full.pkl"))
    model_early    = joblib.load(os.path.join(MODEL_DIR, "model_early.pkl"))
    scaler_full    = joblib.load(os.path.join(MODEL_DIR, "scaler_full.pkl"))
    scaler_early   = joblib.load(os.path.join(MODEL_DIR, "scaler_early.pkl"))
    features_full  = joblib.load(os.path.join(MODEL_DIR, "features_full.pkl"))
    features_early = joblib.load(os.path.join(MODEL_DIR, "features_early.pkl"))
    print("All models loaded successfully")
except FileNotFoundError as e:
    print(f"Model file not found: {e}")

app = FastAPI(title="HPDC Casting Defect Prediction API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ShotData(BaseModel):
    Status            : float = Field(...)
    Lo_V              : float = Field(...)
    V_rise            : float = Field(...)
    P_rise            : float = Field(...)
    prev_defect       : int   = Field(0)
    Hi_V              : Optional[float] = None
    Intensify         : Optional[float] = None
    Biscuit_Thick     : Optional[float] = None
    Cast_pressure     : Optional[float] = None
    Metal_temperature : Optional[float] = None

class EarlyData(BaseModel):
    Status      : float = Field(...)
    Lo_V        : float = Field(...)
    V_rise      : float = Field(...)
    P_rise      : float = Field(...)
    prev_defect : int   = Field(0)

class FindingItem(BaseModel):
    parameter: str; label: str; unit: str; value: float
    normal_mean: float; normal_range: str; z_score: float
    direction: str; severity: str; severity_icon: str
    is_anomaly: bool; message: str

class DiagnosisResult(BaseModel):
    model_type: str; overall_severity: str; anomaly_count: int
    summary: str; root_causes: List[FindingItem]; all_findings: List[FindingItem]

class PredictionResponse(BaseModel):
    model_type: str; prediction: int; probability_defect: float
    confidence: str; action: str; latency_ms: float
    diagnosis: Optional[DiagnosisResult] = None

class CombinedResponse(BaseModel):
    early: PredictionResponse; full: Optional[PredictionResponse]
    decision: str; message: str

def build_confidence(prob):
    if prob < 0.35: return "LOW"
    if prob < 0.65: return "MEDIUM"
    return "HIGH"

def build_action(pred, prob, model):
    if model == "early":
        if pred == 1 and prob >= 0.6: return "STOP MACHINE - HIGH RISK"
        if pred == 1: return "WARNING - MONITOR CLOSELY"
        return "CONTINUE"
    else:
        if pred == 1 and prob >= 0.7: return "REJECT PART - DEFECT CONFIRMED"
        if pred == 1: return "FLAG FOR INSPECTION"
        return "PART APPROVED"

def _predict(data_dict, features, scaler, model, model_type):
    t0    = time.time()
    row   = np.array([[data_dict.get(f, 0.0) for f in features]], dtype=float)
    row_s = scaler.transform(row)
    pred  = int(model.predict(row_s)[0])
    prob  = float(model.predict_proba(row_s)[0][1])
    ms    = (time.time() - t0) * 1000

    diag = None
    if pred == 1:
        raw  = diagnose(data_dict, features, model_type)
        diag = DiagnosisResult(
            model_type=raw["model_type"], overall_severity=raw["overall_severity"],
            anomaly_count=raw["anomaly_count"], summary=raw["summary"],
            root_causes=[FindingItem(**f) for f in raw["root_causes"]],
            all_findings=[FindingItem(**f) for f in raw["all_findings"]],
        )

    return PredictionResponse(
        model_type=model_type, prediction=pred,
        probability_defect=round(prob,4), confidence=build_confidence(prob),
        action=build_action(pred, prob, model_type),
        latency_ms=round(ms,3), diagnosis=diag,
    )

@app.get("/health")
def health():
    return {"status":"ok","models":["model_full","model_early"],
            "features":{"full":len(features_full),"early":len(features_early)}}

@app.post("/predict_early", response_model=PredictionResponse)
def predict_early(data: EarlyData):
    return _predict(data.dict(), features_early, scaler_early, model_early, "early")

@app.post("/predict_full", response_model=PredictionResponse)
def predict_full(data: ShotData):
    d = {k:(v if v is not None else 0.0) for k,v in data.dict().items()}
    return _predict(d, features_full, scaler_full, model_full, "full")

@app.post("/predict_both", response_model=CombinedResponse)
def predict_both(data: ShotData):
    d = {k:(v if v is not None else 0.0) for k,v in data.dict().items()}
    early_result = _predict(d, features_early, scaler_early, model_early, "early")

    if early_result.prediction == 1:
        return CombinedResponse(early=early_result, full=None, decision="STOPPED",
            message="EARLY MODEL detected defect risk. Machine halted.")

    full_result = _predict(d, features_full, scaler_full, model_full, "full")
    decision = "DEFECT_CONFIRMED" if full_result.prediction == 1 else "APPROVED"
    message  = ("Full model confirmed defect — reject part."
                if full_result.prediction == 1
                else "Both models agree: No defect. Part approved.")
    return CombinedResponse(early=early_result, full=full_result,
                            decision=decision, message=message)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
