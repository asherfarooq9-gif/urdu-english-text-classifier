# Urdu / English headline topic classifier

Classifies short news-style headlines into **politics, sports, business, entertainment,
technology**. It handles **Urdu script, English and (heuristically) Roman Urdu**, with
Unicode-correct Urdu preprocessing, a calibrated classical baseline, an evaluation suite
with bootstrap confidence intervals, error-analysis tooling, and a small FastAPI service that
**abstains** when it is not confident.

> ## Status: read this first
> **The only data in this repo is a 100-headline TOY set** written by an AI assistant for
> tests and the demo (`data/toy/`). The Urdu text has **not been reviewed by a native
> speaker**; the owner must review it. **Every number below is a smoke test, not a benchmark.**
>
> | | |
> |---|---|
> | **Run here** | 74 unit/integration tests (97% line+branch coverage), ruff, mypy `--strict`, bandit, pip-audit; `train`, `evaluate`, `errors`, `validate-data`; the API served locally and called with `curl`; tests on Python 3.11, 3.12 and 3.13 |
> | **NOT run here** | the transformer fine-tune loop (needs torch + downloadable weights; **UNTESTED**); the Docker image (no Docker daemon in the sandbox: **build not tested**); GitHub Actions (workflow written, never executed); anything on real Urdu data |
> | **Owner must run** | review the toy Urdu text; download a real dataset and follow [`docs/REAL_DATA.md`](docs/REAL_DATA.md) to get real numbers; optionally the transformer on Colab |

## Architecture

```mermaid
flowchart LR
  T[raw text] --> N[normalize: NFKC, letter variants,<br/>diacritics, ZWNJ, digits, URLs]
  N --> W[word TF-IDF 1-2]
  N --> C[char TF-IDF 2-5<br/>Urdu spaces squeezed]
  W --> U[FeatureUnion]
  C --> U
  U --> L[logreg / linear SVM<br/>+ sigmoid calibration]
  L --> P[probabilities]
  P --> A{confidence >= threshold?}
  A -- yes --> Y[label]
  A -- no --> Z[abstain: label null]
  T --> G[script / Roman-Urdu heuristic<br/>metadata + eval slices only]
```

Modules (`src/urduclf/`): `preprocess`, `tokenize`, `langid`, `data` (schema + validation),
`model`, `evaluate`, `errors`, `api`, `config`, `cli`, `transformer` (optional).

## Quickstart

```bash
uv venv .venv && uv pip install -p .venv/bin/python -r requirements-dev.txt -e .   # Python >= 3.12 pins
# (Python 3.11: `pip install -e ".[dev]"` resolves compatible versions)
.venv/bin/urduclf validate-data                 # schema, leakage, balance on data/toy
.venv/bin/urduclf train                         # writes models/baseline.joblib (+ .meta.json checksum)
.venv/bin/urduclf evaluate --report reports/eval.md
.venv/bin/urduclf errors                        # misclassified held-out examples
.venv/bin/urduclf serve                         # http://127.0.0.1:8000
```

```bash
curl -s localhost:8000/classify -H 'content-type: application/json' \
  -d '{"text":"قومی ٹیم کے کپتان نے پریس کانفرنس میں حکمت عملی بتا دی"}'
```

Real output from this repo's toy-trained model (a smoke test, not evidence of accuracy):

```json
{"label":"sports","abstained":false,"top_label":"sports","confidence":0.6033,"threshold":0.45,
 "probabilities":{"business":0.0329,"entertainment":0.2549,"politics":0.0541,"sports":0.6033,"technology":0.0547},
 "detected":{"language":"urdu","script":"arabic","heuristic":false}}
```

`label: null, abstained: true` is returned when the top probability is below the threshold.
`GET /health` returns only `{"status":"ok"}`; `/docs` and `/openapi.json` are disabled. Errors: `401` bad/missing key, `413` body too large, `422` empty/invalid/too-long text.

## Configuration (env vars, prefix `URDUCLF_`, see `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `models/baseline.joblib` | model file (checksum sidecar required) |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | **non-loopback host requires `API_KEY`**, else startup fails |
| `API_KEY` | unset | if set (>= 16 chars), `X-API-Key` header required on `/classify` |
| `ABSTAIN_THRESHOLD` | `0.45` | below this top-probability the answer is `null` |
| `MAX_TEXT_CHARS` / `MAX_BODY_BYTES` | `1000` / `8192` | input limits |

## Measured results (TOY data only; seed 0; regenerate with `urduclf evaluate`)

Full output in [`docs/TOY_SMOKE_RESULTS.md`](docs/TOY_SMOKE_RESULTS.md). Logistic regression,
word+char TF-IDF, 1000 bootstrap resamples:

| Evaluation (TOY, smoke test) | n | macro-F1 | 95% CI |
|---|---|---|---|
| 5-fold CV on the 80 training items | 80 | 0.391 | [0.283, 0.482] |
| held-out 20 items | 20 | 0.750 | [0.494, 0.917] |

The gap between the two rows, and the width of the intervals, show how little these data can
tell you. The linear SVM gave 0.412 on the same CV. Chance for 5 balanced classes is about
0.2. **Do not quote any of these as the model's accuracy.**

## Development

```bash
.venv/bin/pytest --cov              # 74 tests, 97% coverage (measured)
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy                      # strict
.venv/bin/bandit -q -r src
.venv/bin/pip-audit -r requirements.txt --no-deps --disable-pip
```

CI (`.github/workflows/ci.yml`): Python 3.11/3.12/3.13, `permissions: contents: read`, actions
pinned by commit SHA. Docker: base image pinned by digest, non-root, health check; compose
binds `127.0.0.1` only and mounts the model read-only.

## Limitations

* Toy data, no real benchmark, unreviewed Urdu (see Status).
* Roman Urdu detection is a word-list heuristic; Roman Urdu has no spelling standard.
* Arabic-script text is assumed Urdu; Arabic/Persian/Pashto/Sindhi are not told apart.
* Topic labels only; headlines only (no long documents); no multi-label.
* Calibration needs real data; on the toy set the held-out ECE is 0.25.
* Model files are pickles: only load models you trained (checksum is integrity, not authenticity).
* No rate limiting or TLS in the service; no load or latency measurements were taken.

## What I would do next

1. Real dataset run via `docs/REAL_DATA.md`, native-speaker review of labels and a sample.
2. Split by source/date to measure leakage from outlet boilerplate.
3. Run the transformer on the same split and compare with CIs; check Roman Urdu separately.
4. Replace the Roman Urdu word lists with a trained, benchmarked detector.
5. Rate limiting, request logging without text, and a model registry instead of pickles.
