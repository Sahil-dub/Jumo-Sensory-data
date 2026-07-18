# JUMO NC Recommender — FastAPI service

Serves Option A NC recommendations. Bundles the trained models in the image (no DB needed).

## Build the models first
From the repo root:
```
python src/train_and_save_models.py --feat-dir Outputs/by_type --out-dir api/model_artifacts
```

## Run with Docker
```
cd api
docker compose up --build
```
- API docs:   http://localhost:8000/docs
- Health:     http://localhost:8000/health

## Run without Docker
```
cd api
pip install -r requirements.txt
MODEL_DIR=model_artifacts uvicorn main:app --port 8000
```

## Example request
```
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"sensor_type":"PCA","sensor_group":"1.2005.1M","features":{"r0_pt_mean":316.4,"substrat_type_id":"20.0","laser_zielwert_faktor":"2"}}'
```

Honest scope: recommends the NC consistent with reliable operator practice. Does not
guarantee the final resistance (paste is unknown at trim time).