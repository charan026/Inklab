# AI / ML engineering portfolio

Three reproducible, API-served learning prototypes covering retrieval, classification, and anomaly detection. These are **AI-assisted portfolio additions**, not evidence of prior employment, independent authorship, or production deployment. Review, extend, and explain them before presenting them in interviews.

| Project | Approach | Reproducible result |
| --- | --- | --- |
| Explainable document retrieval | TF-IDF unigram/bigram similarity, passage-level attribution, abstention | 6/6 authored benchmark queries retrieved the expected source or abstained |
| Vision digit classifier | Standardized multinomial logistic regression on scikit-learn's built-in 8×8 handwritten digits | 97.78% accuracy, 97.76% macro-F1 on 450 held-out digits |
| Telemetry anomaly detection | Isolation Forest fit to normal traffic; score threshold calibrated separately | ROC-AUC 0.918, precision 0.812, recall 0.633; 4.4% normal false-alert rate (synthetic) |

Results obtained locally with Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. The retrieval benchmark is a tiny hand-authored smoke test, not a general QA benchmark; the telemetry experiment is simulated and is not validated on real system logs.

## Setup and evaluation

From this folder:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest -v
python retrieve.py --evaluate
python vision.py --evaluate
python telemetry.py --evaluate
```

## Services

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive OpenAPI examples. No external API key, account, or model download is needed. Models train on first use and remain cached in process; this is a local demo, not a hardened hosted service.

| Endpoint | Purpose |
| --- | --- |
| GET /health | Process health |
| POST /retrieve | Search bundled documents with source passages and confidence-like similarity |
| POST /digit | Classify a flattened 8×8 image (64 grayscale values, each 0–16) |
| POST /anomaly | Score CPU %, latency ms, error %, and requests/sec |
| GET /metrics | Held-out evaluation for vision and synthetic telemetry |

Examples:

```bash
python retrieve.py "When do access tokens expire?"
python retrieve.py --docs ./your_documents "How do backups work?"
python vision.py --sample 0
python telemetry.py --values 65 450 8 500
```

## Architecture

```text
Local documents ──> passage split ──> TF-IDF ──> cosine similarity ──> citation/abstain
8×8 digits ───────> stratified split ──> scaling ──> logistic regression ──> top-3
Synthetic metrics > normal training ──> isolation forest ──> calibration ──> alert
                                     FastAPI + input validation + unit tests
```

## Design and limitations

- Retrieval is **extractive and lexical**, not an LLM or a semantic RAG system. It returns the best passage rather than inventing an answer. Similarity is not a calibrated probability. The local CLI supports private UTF-8 text and Markdown documents.
- Vision uses scikit-learn's built-in labeled digits dataset, not MNIST or a CNN. Splits are stratified with a fixed seed, scaling is fit on training data only, and the output includes candidate class probabilities, not a certainty guarantee. It has not been tested against camera photos.
- Telemetry uses generated training, calibration and test samples. The calibration quantile targets approximately 5% false alerts on normal samples; this is not a guarantee for live traffic. The unlabeled training data contain only normal simulated measurements. Real deployment needs drift monitoring and incident review.
- API requests enforce basic input constraints. There is no public deployment, authentication, persistence, rate limit, or monitoring.
- Next steps: evaluate retrieval on held-out human questions and a semantic embedding baseline; evaluate vision on an external corpus and augment images; validate anomaly detection on public time-series data with time-based splits.

## Interview checklist

Explain train/test leakage, sparse vectors, cosine similarity, macro-F1, isolation depth, threshold calibration, precision vs recall, REST input validation, and the tradeoff between abstention and coverage. Reproduce results locally and extend one experiment independently.
