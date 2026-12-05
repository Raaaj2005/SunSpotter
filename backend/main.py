"""
SunSpotter v2 - FastAPI backend.

Run from the backend folder:   uvicorn main:app --reload --port 8000

Endpoints
  GET  /                     health check
  GET  /api/metrics          test-set scores saved by step 4
  GET  /api/historical       rows of the forecast dataset (for charts)
  GET  /api/active-regions   sample of regions scored live by the flare classifier
  POST /api/predict          three forecasts for one sunspot: will / how strong / when
"""
import json
import os
from datetime import datetime, timedelta, timezone
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML = os.path.join(BASE_DIR, "ml")

app = FastAPI(title="SunSpotter API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

clf = joblib.load(os.path.join(ML, "flare_classifier.joblib"))
intensity_model = joblib.load(os.path.join(ML, "flare_intensity.joblib"))
timing_model = joblib.load(os.path.join(ML, "flare_timing.joblib"))
scaler = joblib.load(os.path.join(ML, "feature_scaler.joblib"))
FEATURES: List[str] = joblib.load(os.path.join(ML, "feature_list.joblib"))

DATA_PATH = os.path.join(BASE_DIR, "data", "flare_forecast_dataset.csv")
METRICS_PATH = os.path.join(ML, "metrics.json")
dataset = pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else pd.DataFrame()


class RegionInput(BaseModel):
    sunspot_area_msh: float = Field(..., gt=0, example=600.0)
    magnetic_complexity: int = Field(..., ge=0, le=3, description="0=Alpha 1=Beta 2=Beta-Gamma 3=Beta-Gamma-Delta (automated)")
    total_magnetic_flux: float = Field(..., gt=0, example=40.0, description="units of 1e21 Mx")
    growth_rate_24h_pct: float = Field(..., example=10.0)
    pil_gradient: float = Field(..., ge=0, example=40.0, description="field gradient along the inversion line, G/pixel")


def flux_to_class(f: float) -> str:
    for letter, base in (("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7), ("A", 1e-8)):
        if f >= base:
            return f"{letter}{f / base:.1f}"
    return "A0.0"


def risk_bucket(p: float) -> str:
    if p < 0.25:
        return "LOW"
    if p < 0.5:
        return "MODERATE"
    if p < 0.75:
        return "HIGH"
    return "SEVERE"


def score(row: pd.DataFrame) -> dict:
    X = scaler.transform(row[FEATURES])
    prob = float(clf.predict_proba(X)[0, 1])
    peak_flux = float(10 ** intensity_model.predict(X)[0])
    hours = float(max(np.expm1(timing_model.predict(X)[0]), 0.0))
    return {
        "flare_probability": round(prob, 4),
        "risk_level": risk_bucket(prob),
        "predicted_peak_flux_wm2": peak_flux,
        "predicted_flare_class": flux_to_class(peak_flux),
        "predicted_hours_to_flare": round(hours, 2),
        "predicted_onset_utc": (datetime.now(timezone.utc) + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M UTC"),
    }


@app.get("/")
def health():
    return {"status": "ok", "service": "SunSpotter API v2"}


@app.get("/api/metrics")
def metrics():
    if not os.path.exists(METRICS_PATH):
        raise HTTPException(status_code=404, detail="Run step 4 to create metrics.json")
    with open(METRICS_PATH) as f:
        return json.load(f)


@app.post("/api/predict")
def predict(region: RegionInput):
    try:
        row = pd.DataFrame([region.dict()])
        return score(row)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/historical")
def historical(limit: int = 300):
    if dataset.empty:
        return []
    out = dataset.tail(limit).replace({np.nan: None})
    return out.to_dict(orient="records")


@app.get("/api/active-regions")
def active_regions(n: int = 6):
    if dataset.empty:
        return []
    sample = dataset.sample(min(n, len(dataset)), random_state=int(datetime.now().timestamp()) % 10000)
    out = []
    for _, r in sample.iterrows():
        row = pd.DataFrame([{f: r[f] for f in FEATURES}])
        res = score(row)
        out.append({
            "active_region_id": r["active_region_id"],
            "date": r["date"],
            "sunspot_area_msh": float(r["sunspot_area_msh"]),
            "magnetic_complexity": int(r["magnetic_complexity"]),
            "flare_probability": res["flare_probability"],
            "risk_level": res["risk_level"],
            "predicted_flare_class": res["predicted_flare_class"],
            "predicted_hours_to_flare": res["predicted_hours_to_flare"],
        })
    return out
