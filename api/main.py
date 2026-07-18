"""
Run locally:
  pip install fastapi uvicorn joblib scikit-learn pandas
  uvicorn main:app --reload --port 8000
  # docs at http://localhost:8000/docs
"""
import os
import glob
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Optional, Union

MODEL_DIR = os.environ.get("MODEL_DIR", "model_artifacts")
app = FastAPI(title="JUMO Laser-Trim NC Recommender",
              description="Recommends the Nominal Correction (NC) for laser trimming. "
                          "Does not guarantee the final resistance (paste is downstream).",
              version="1.0")

MODELS: Dict[str, dict] = {}


@app.on_event("startup")
def load_models():
    for path in glob.glob(os.path.join(MODEL_DIR, "*_optionA.joblib")):
        t = os.path.basename(path).split("_")[0]
        MODELS[t] = joblib.load(path)


class RecommendRequest(BaseModel):
    sensor_type: str
    features: Dict[str, Optional[Union[float, str]]] = {}
    sensor_group: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": sorted(MODELS.keys())}


@app.get("/models")
def models():
    if not MODELS:
        raise HTTPException(503, "No models loaded.")
    return {t: {"n_features": len(v["features"]), "features": v["features"]}
            for t, v in MODELS.items()}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    t = req.sensor_type.upper()
    if t not in MODELS:
        raise HTTPException(404, f"No model for sensor_type '{t}'. "
                                 f"Available: {sorted(MODELS.keys())}")
    m = MODELS[t]
    feat = m["features"]
    numeric = set(m.get("numeric", []))
    missing_ind = set(m.get("missing", []))   # __missing flag columns: default to 1 (absent)
    import math
    import numpy as np
    row = {}
    for f in feat:
        v = req.features.get(f)
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            v = None
        row[f] = v
    if req.sensor_group is not None and "sensor_group" in feat:
        row["sensor_group"] = req.sensor_group
    # build DataFrame with correct dtypes so the pipeline's imputer can fill gaps:
    #  - missing-indicator flags -> default 1 ("value absent") when not supplied
    #  - numeric measurements -> use supplied value; if absent, default 0.0 (a safe neutral
    #    value; some columns like 'zyklen' were empty in the training era and their imputer
    #    cannot fill them, so we must supply a concrete number)
    #  - categorical -> object (the imputer fills these from the learned mode)
    data = {}
    for f in feat:
        v = row.get(f)
        if f in missing_ind:
            try:
                data[f] = pd.Series([1.0 if v is None else float(v)], dtype="float64")
            except (TypeError, ValueError):
                data[f] = pd.Series([1.0], dtype="float64")
        elif f in numeric:
            try:
                data[f] = pd.Series([0.0 if v is None else float(v)], dtype="float64")
            except (TypeError, ValueError):
                data[f] = pd.Series([0.0], dtype="float64")
        else:
            data[f] = pd.Series([v], dtype="object")
    X = pd.DataFrame(data)[feat]
    try:
        nc = float(m["pipeline"].predict(X)[0])
    except Exception as e:
        raise HTTPException(422, f"Prediction failed for the given features: {e}")
    if math.isnan(nc) or math.isinf(nc):
        raise HTTPException(422, "Model produced an invalid value for these inputs.")
    return {"sensor_type": t, "recommended_nc": round(nc, 4),
            "note": "NC consistent with reliable operator practice; final resistance not "
                    "guaranteed (paste unknown at trim time)."}