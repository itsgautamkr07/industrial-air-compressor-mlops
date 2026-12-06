from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
app = FastAPI(title="Industrial Air Compressor Predictive Maintenance API", version="1.0.0")
MODEL_PATH = "models/final_model_pipeline.joblib"
_model = None
def load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model
class CompressorFeatures(BaseModel):
    discharge_pressure: float = Field(..., ge=0.0, le=20.0)
    motor_temperature: float = Field(..., ge=-20.0, le=200.0)
    vibration: float = Field(..., ge=0.0, description="Vibration must be >= 0 mm/s")
    duty_cycle: float = Field(..., ge=0.0, le=100.0, description="Duty cycle must be <= 100%")
    days_since_service: int = Field(..., ge=0)
    filter_pressure_drop: float = Field(..., ge=0.0)
    cooling_airflow: float = Field(..., ge=0.0, le=100.0)
    standby_compressor: Literal[0, 1]
@app.get("/health")
def health():
    clf = load_model()
    return {"status": "ok", "model_loaded": clf is not None}
@app.post("/predict")
def predict(payload: CompressorFeatures):
    try:
        clf = load_model()
        df = pd.DataFrame([payload.model_dump()])
        pred = int(clf.predict(df)[0])
        status = "Shutdown Risk" if pred == 1 else "Normal Operation"
        return {
            "prediction": pred,
            "status": status,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
