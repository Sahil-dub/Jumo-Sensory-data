"""
train_and_save_models.py - fit the models and serialize them for serving.

The FastAPI service loads these artifacts instead of retraining, so the container is
self-contained and fast. Bundling the model into the image (rather than pulling from a
database at runtime) keeps deployment simple and removes a network dependency.

Run:
  python src/train_and_save_models.py --feat-dir Outputs/by_type --out-dir Outputs/model_artifacts
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import joblib
from sklearn.linear_model import Ridge

from step05c_nctr_model import load_type
from modeling import build_preprocessor, build_pipeline

ALPHA = {"PCA": 10.0, "PCS": 100.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default="Outputs/by_type")
    ap.add_argument("--out-dir", default="Outputs/model_artifacts")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for T in ["PCA", "PCS"]:
        if not os.path.exists(os.path.join(args.feat_dir, f"{T}_features.csv")):
            continue
        tr, te, n, m, c = load_type(args.feat_dir, T)
        feat = n + m + c
        pipe = build_pipeline(build_preprocessor(n, m, c), Ridge(alpha=ALPHA[T]))
        pipe.fit(tr[feat], tr["_y"].values)
        path = os.path.join(args.out_dir, f"{T}_optionA.joblib")
        joblib.dump({"pipeline": pipe, "features": feat, "alpha": ALPHA[T],
                     "numeric": n, "missing": m, "categorical": c}, path)
        print(f"{T}: saved -> {path} ({len(feat)} features)")


if __name__ == "__main__":
    main()