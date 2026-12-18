"""FastAPI inference service that loads a registered model and serves predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from fastapi import FastAPI
from pydantic import BaseModel

from model import MLP

app = FastAPI(title="MLOps Platform — Inference API")

MODEL: MLP | None = None
METADATA: dict[str, Any] = {}


class PredictRequest(BaseModel):
    features: list[float]


class PredictResponse(BaseModel):
    prediction: int
    probabilities: list[float]
    model_version: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if MODEL is None:
        raise RuntimeError("Model not loaded")
    x = np.array([req.features], dtype=np.float64)
    probs = MODEL.predict_proba(x)[0]
    pred = int(np.argmax(probs))
    return PredictResponse(
        prediction=pred,
        probabilities=[float(p) for p in probs],
        model_version=METADATA.get("version"),
    )


def load_model_from_registry(model_ref: str) -> tuple[MLP, dict[str, Any]]:
    """Load a model either from a manifest.json (registry) or a raw .npz file."""
    path = Path(model_ref)
    metadata: dict[str, Any] = {}

    if path.suffix == ".json" and path.name == "manifest.json":
        with open(path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        latest = manifest.get("latest")
        if latest is None:
            raise FileNotFoundError("No latest model in manifest")
        entry = next(v for v in manifest["versions"] if v["version"] == latest)
        model_path = Path(entry["model_path"])
        metadata = entry
    else:
        model_path = path

    model = MLP.load(model_path)
    return model, metadata


def main() -> None:
    global MODEL, METADATA

    parser = argparse.ArgumentParser(description="Run the MLOps inference API")
    parser.add_argument("--model", required=True, help="Path to manifest.json or model.npz")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    MODEL, METADATA = load_model_from_registry(args.model)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()