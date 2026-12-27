# InkLab

**[Try InkLab live](https://charan026.github.io/Ml_2026/)** · [Model card](docs/model-card.md) · [Test results](artifacts/report.json)

Draw a digit in your browser. All three trained networks run on your device with ONNX Runtime Web. The public edition uses local keyword matching for questions. The Python edition below includes LangGraph, LangChain and optional Ollama generation.

**When should three neural networks be trusted to read a handwritten digit?** InkLab lets you draw a digit, inspect each model’s evidence and explore what happens when a review policy encounters unfamiliar handwriting.

On 10,000 held-out MNIST images, the ensemble got **99.32%** right. Requiring unanimous votes and at least 90% confidence flagged 380 images and caught **65 of 68 errors**. The most useful demo starts with the three mistakes that got through.

![InkLab drawing board, calibrated model predictions and occlusion maps](docs/playground.png)

## Run locally

The repository includes trained CPU weights, a reference gallery and the evaluation report. The default experience works without an API key, model download or additional service.

Use Python 3.12 on Linux x86-64, or run the Docker image.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn inklab.api:app --port 8000
```

```bash
docker build -t inklab .
docker run --rm -p 127.0.0.1:8000:8000 inklab
```

Open [the playground](http://127.0.0.1:8000/) or [the API explorer](http://127.0.0.1:8000/docs). The web UI uses plain JavaScript modules, CSS and Canvas. FastAPI serves all playground assets. The interactive API docs load Swagger UI from a CDN.

If a Docker builder sits behind a TLS inspection proxy, pass the approved CA bundle at build time with `docker build --secret id=ca_bundle,src=/etc/ssl/certs/ca-certificates.crt -t inklab .`. The optional mount lasts for the dependency installation step.

## A two-minute demo

1. **Playground** — Draw a 7, add a crossbar, then undo it. Compare the votes and heatmaps. Use **Ask InkLab** to ask “Which strokes matter?”.
2. **Benchmarks** — Select a digit in the failure explorer. Compare the true label with the confident prediction. Check whether similar training digits resemble the image.
3. **Pipeline** — Inspect the actual LangGraph path and timings. Return to Benchmarks and choose *Flagged examples* to trigger the review branch.
4. **Review threshold simulator** — Raise the cutoff from 90% to 99%. Compare the number of accepted errors and the human workload on upright and rotated digits. The slider only replays the benchmark.
5. Export the run or benchmark JSON for analysis. The run includes the original raster, normalized input, probabilities, neighbor pixels, heatmaps, rotation results, node timings and model fingerprint.

## What the evaluation shows

| Model | Parameters | Test accuracy | Log loss ↓ | ECE ↓ |
|---|---:|---:|---:|---:|
| Convolutional network | 156,650 | 99.29% | 0.0192 | 0.158% |
| Multilayer perceptron | 226,602 | 98.80% | 0.0354 | 0.132% |
| Vision Transformer | 71,946 | 98.72% | 0.0403 | 0.187% |
| Equal-weight ensemble | 455,198 | **99.32%** | 0.0235 | 0.678% |

The ensemble made three fewer errors than the CNN across 10,000 images. The CNN alone had lower log loss, lower calibration error and a smaller inference footprint. This single experiment gives little evidence for a repeatable accuracy gain. The ensemble’s practical value here is making disagreement visible.

**A distribution shift breaks the apparent reliability.** With the same review rule, 3 of 9,620 accepted upright digits were wrong. At +30°, 84 of 7,489 accepted digits were wrong. At −45°, overall accuracy fell to 57.14%. All rotation results use the original labels, even when the rotated digit becomes ambiguous.

See the [model card](docs/model-card.md) and [machine-readable report](artifacts/report.json) for calibration, confusion matrices and experiment details.

## System design

```mermaid
flowchart LR
    A[Canvas or MNIST sample] --> B[Prepare 28 × 28 input]
    B --> C[CNN + MLP + ViT]
    C --> D[Temperature scaling and soft vote]
    D -->|Disagreement or low score| E[Rank alternatives]
    D -->|Pass| F[Find CNN neighbors]
    E --> F
    F --> G[Occlude patches]
    G --> H[Rotate and rescore]
    H --> I[Run report]
    I --> J[LangChain evidence retrieval]
    K[Benchmark report] --> J
    J --> L[Local excerpts or optional Ollama]
```

- [PyTorch](inklab/models.py) handles inference and feature extraction. All three architectures train from scratch.
- [LangGraph](inklab/engine.py) owns per-request state and conditional routing. Every node runs locally. Its execution trace powers the Pipeline view.
- [LangChain](inklab/assistant.py) ranks eight topics using TF-IDF over curated terms and returns source-labeled observations built from the current run. Each question recomputes evidence on the server. The default assistant is extractive, has a narrow vocabulary and has no conversation memory.
- **Optional generation** uses a LangChain prompt, ChatOllama and a string parser. With Ollama running locally and a compatible chat model already installed, start the server with `INKLAB_OLLAMA_MODEL=your-model-name python -m uvicorn inklab.api:app`. The assistant sends the question and retrieved text to Ollama. Verify generated claims against the source panels. Connection failures fall back to local evidence.

## Reproduce and test

Run the following in the activated environment. Training downloads checksum-verified MNIST files into the ignored `data/` directory. These commands replace the bundled artifacts. Restart the server after both steps finish.

```bash
python -m inklab.train
python -m inklab.evaluate
python -m pytest -q
```

To test the interface, keep the server running and use a second terminal with the same environment.

```bash
python -m pip install playwright==1.62.0
python -m playwright install chromium
python tests/browser_smoke.py
```

[GitHub Actions](.github/workflows/checks.yml) runs lint, format checks, model and API tests, and the browser workflow against bundled weights. Tests use the local retrieval path.

## Browser deployment

GitHub Pages serves the generated site from the root of the `gh-pages` branch. The deployment uses only relative asset paths. The worker runs WebAssembly inference, occlusion tests, rotation and gallery search locally. The full Python server remains available for API users.

To rebuild the static edition, start with the Python environment above and Node.js 22 or later. The exporter verifies the model fingerprint and validates the exported ONNX graph.

```bash
python -m pip install onnx==1.19.1
npm ci --prefix site --ignore-scripts
python -m inklab.export_site
python -m http.server 4173 --bind 127.0.0.1 --directory _site
```

With the Python service running on port 8000 as well, run `python tests/browser_parity.py` in another terminal. It compares the browser and server on one test image of each digit plus the missed errors. To publish an updated release, push the contents of `_site/` to the root of `gh-pages` including `.nojekyll`. Run [Live demo](.github/workflows/live.yml) after Pages finishes deploying.

## API example

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000/api/") as client:
    pixels = client.get("samples/0").json()["pixels"]
    run = client.post("analyze", json={"pixels": pixels}).json()
    print(run["ensemble"], run["review"])
    answer = client.post("ask", json={"pixels": pixels, "question": "How stable is it?"})
    print(answer.json())
```

Inputs are row-major integer intensities from 0 to 255, with bright ink on black. Send 784 values for an aligned sample or 12,544 for a 112×112 sketch. `GET /api/report` lists bundled sample IDs.

## Scope

InkLab is a single-digit research demo. Letters, blank-like marks and out-of-domain images can fool every model. It has no authentication or rate limiting. Keep it on a trusted network or put access controls and request limits in front of it. The application does not persist submitted drawings. Exported files include pixels, and any external tracing you enable may capture request data.

Data credits and artifact provenance are in the [model card](docs/model-card.md). The UI bundles [Inter](web/fonts/Inter-LICENSE) and [Lucide icons](web/Lucide-LICENSE).
