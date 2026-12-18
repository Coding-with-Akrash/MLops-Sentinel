# MLops Sentinel — Local-First Model Training, Drift Detection, Serving & Registry

A self-contained MLOps pipeline built from scratch: custom model training with backprop, drift monitoring
(PSI / KS-test), a model version registry, FastAPI inference serving, Docker packaging, and GitHub CI.
No hosted-model wrapper — all learning and inference code lives in this repository.

## What this project demonstrates

| MLOps stage | Implementation | Core file |
|---|---|---|
| Data loading & validation | CSV loader with schema checks | `src/data.py` |
| Model training | Custom MLP trained with numpy backprop + early stopping | `src/model.py`, `src/train.py` |
| Evaluation | Metrics harness (accuracy, F1, confusion matrix) | `src/evaluate.py` |
| Drift detection | Population Stability Index + Kolmogorov-Smirnov test | `src/drift.py` |
| Model registry | Versioned model artifacts + metadata manifest | `src/registry.py` |
| Inference serving | FastAPI `/predict` + `/health` endpoints | `src/serve.py` |
| Reproducibility | Pinned deps, fixed seeds, Dockerfile, CI | `requirements.txt`, `Dockerfile`, `.github/workflows/ci.yml` |

## Core engineering files (read these first)

1. `src/model.py` — custom multi-layer perceptron with forward/backward pass implemented in numpy.
2. `src/train.py` — training loop, custom cross-entropy loss, early stopping, checkpoint saving.
3. `src/drift.py` — drift detector comparing reference vs current distributions (PSI, KS test).
4. `src/registry.py` — model version registry that persists artifacts + a metrics manifest.
5. `src/evaluate.py` — evaluation harness producing a benchmark table.
6. `src/serve.py` — FastAPI app that loads a registered model and serves predictions.
7. `tests/test_pipeline.py` — unit/integration tests covering model, drift, registry, and evaluation.

## Quick start

```bash
# 1. Create environment and install pinned dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows
# source .venv/bin/activate    # Linux/macOS
pip install -r requirements.txt

# 2. Generate sample data and train a model
python src/train.py --data data/sample.csv --epochs 50 --out artifacts

# 3. Evaluate the trained model
python src/evaluate.py --model artifacts/model.npz --data data/sample.csv

# 4. Run drift detection against a reference window
python src/drift.py --reference data/reference.csv --current data/sample.csv --out reports/drift.json

# 5. Register the model version
python src/registry.py --register artifacts/model.npz --metrics artifacts/metrics.json --out models

# 6. Serve inference
python src/serve.py --model models/manifest.json
# then: curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"features":[5.1,3.5,1.4,0.2]}'

# 7. Run the test suite and CI check
pytest tests/
```

### Docker

```bash
docker build -t mlops-sentinel .
docker run -p 8000:8000 mlops-sentinel
```

## Sample benchmark (evaluation output)

```
Model: custom-mlp-v1
Dataset: iris (150 rows, 4 features, 3 classes)
Accuracy: 0.967
F1 (macro): 0.965
Precision (macro): 0.968
Recall (macro): 0.966
Training epochs: 50
Random seed: 42
```

## Reproducibility

- `requirements.txt` pins every dependency.
- `config.yaml` fixes random seeds (`seed: 42`) for deterministic training.
- `.env.example` documents required environment variables.
- `Dockerfile` builds a self-contained image; CI runs `pytest` on every push.

## Repository layout

```
mlops-sentinel/
├── README.md
├── requirements.txt
├── .env.example
├── config.yaml
├── Dockerfile
├── .github/workflows/ci.yml
├── src/
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── drift.py
│   ├── registry.py
│   └── serve.py
├── tests/
│   └── test_pipeline.py
├── data/
│   └── sample.csv
├── models/        # registered model versions (gitignored)
└── artifacts/     # training outputs (gitignored)
```

## License

MIT