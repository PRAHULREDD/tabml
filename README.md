# tabml

Upload a tabular file + target column. Get a ranked leaderboard and the top-K models as **ONNX files**, each with CV score, holdout check, CPU latency, size and an ONNX-vs-sklearn parity check. Includes a leak check, a web UI, and a predict page. An optional LangGraph search loop tries to beat the baselines (offline fixed search, not an LLM).

Plan and prior-art comparison: `docs/PROJECT_CONTEXT.md`. What is built vs planned: bottom of this file.

## How it fits together

```mermaid
flowchart LR
    U[User] -->|CSV / Parquet / JSONL| FE
    subgraph FE[Entry points]
        UI[Web UI<br/>static/index.html]
        API[FastAPI<br/>api.py]
        CLI[CLI<br/>cli.py, batch.py]
        UI --> API
    end
    API -->|upload| INS[inspector.py<br/>columns, leak scores]
    API --> PIPE
    CLI --> PIPE
    subgraph PIPE[pipeline.py]
        D[data.py<br/>load, profile, leak check,<br/>dates, split] --> M[models.py<br/>11 baselines, 5-fold CV]
        M --> AG{search?}
        AG -->|none| RK[Rank by dev CV]
        AG -->|offline| LP[agents.py<br/>declarative specs]
        LP --> SB[sandbox.py + worker.py]
        SB --> RK
        RK --> EX[export.py<br/>ONNX + parity check]
        EX --> IN[insight.py<br/>importance, curves]
    end
    IN --> OUT[leaderboard.json, models/*.onnx,<br/>report.md, trace.jsonl]
    API -->|predict| ORT[onnxruntime<br/>scores new rows]
    OUT --> ORT
```

## Project structure

```
tabml/
  tabml/                 the package
    cli.py, __main__.py  command line: python -m tabml data.csv --target label
    batch.py             many CSVs in a folder, one summary
    api.py               FastAPI: upload, inspect, run, leaderboard, models, predict, runs
    static/index.html    web UI (one file, no build step)
    inspector.py         columns, guessed target, per-column leak scores (used by the UI)
    pipeline.py          one run, start to finish
    data.py              load, profile, leak check, date parts, split, auto settings
    models.py            11 baseline models per task, CV scoring, preprocessing
    agents.py, spec.py   offline search loop; declarative specs only, never code
    sandbox.py, worker.py  run agent trials with limits (Docker mode untested)
    export.py            ONNX conversion + parity check against sklearn
    insight.py           importance, confusion matrix, ROC/PR, residuals (report only)
    report.py, llm.py    text report; LLM slot (no provider ships)
  tests/                 pytest: pipeline, agents, API
  benchmarks/            OpenML / built-in benchmark vs LightGBM and FLAML
  edge/                  ONNX latency script for small devices
  docs/PROJECT_CONTEXT.md  original plan and prior-art notes
  Dockerfile, Dockerfile.sandbox, docker-compose.yml
  requirements.lock.txt  tested pins (Python 3.13); requirements.txt = unpinned
```

Not in the repo (git-ignored): `runs/` (outputs), `env/` (venv), `.env`, local datasets.

## Automatic settings (from the data, shown in the UI)
- Binary target with a smallest class under 20%: ranking metric PR-AUC (not ROC-AUC) and class weights on (logreg, trees, forests, HistGB, LightGBM, SVM; `scale_pos_weight` for XGBoost). Multiclass: macro-F1.
- Regression target with skew above 1 and all values positive: `ridge`, `gradient_boosting` and `lightgbm` also get a `__log` twin trained on log1p(y). The ONNX file has Exp and Sub nodes appended, so it predicts on the original scale (parity-tested).
- ISO date columns (`2024-05-01`, `2024-05-01 17:30:00`) and native date types become year, month, day, weekday (and hour if it varies). Other date formats are not guessed (day/month order is ambiguous) and are treated as text.
- Text columns keep their 30 most common values (min 5 rows each); other values encode as all zeros.
- After training: permutation importance, confusion matrix, ROC and PR curves, best F1 cut-off (dev data) or residuals, all on the holdout and report-only. Not built: missing-value flag columns, Optuna tuning, group/time splits, stacking.
- The UI also has a Predict page (scores new rows with the ONNX file) and a Past runs list.

## Setup (pip only)
```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                 # expect: passed, 1 skipped (Docker test)
```
Exact versions this was tested with: `requirements.lock.txt`.

## 1. Command line
```
python -m tabml data.csv --target label                          # baselines only, no key needed
python -m tabml data.csv --target price --task regression --top-k 5
python -m tabml data.csv --target label --llm heuristic          # agents with an offline stand-in (no key, not a real LLM)
```
Other flags: `--metric`, `--max-iterations` (1-4), `--max-llm-calls`, `--max-cost-usd`, `--time-budget` (seconds), `--sandbox auto|docker|local`, `--quantize`, `--keep-flagged`.

No API key is needed. The agent loop runs on an offline fixed search (`--llm heuristic`), which is not an LLM. A real LLM can be plugged in by subclassing `BaseLLM` in `tabml/llm.py` (budget, validation, sanitizing are inherited); none ships.

## 2. API
```
uvicorn tabml.api:app --port 8000          # docs at http://localhost:8000/docs
curl -F file=@data.csv -F target=label -F llm=heuristic http://localhost:8000/v1/experiments/run
curl localhost:8000/v1/experiments/<job_id>                       # status
curl -N localhost:8000/v1/experiments/<job_id>/events             # live progress (SSE)
curl "localhost:8000/v1/experiments/<job_id>/leaderboard?objective=speed"
curl -O -J localhost:8000/v1/experiments/<job_id>/models/<model_id>
```
Also: `/report`, `/plot`, `/trace`, `/health`, `/metrics` (Prometheus text). Form fields: `target, task, metric, top_k, quantize, llm (none|heuristic), max_iterations, max_llm_calls, max_cost_usd, time_budget_s`.
Env: `TABML_RUNS_DIR, TABML_WORKERS (default 1), TABML_MAX_UPLOAD_MB (100)`. No auth: do not expose publicly as is.

## 3. Docker sandbox (strong isolation for agent training) - YOU MUST TEST THIS
```
docker build -f Dockerfile.sandbox -t tabml-sandbox .
TABML_SANDBOX=docker python -m tabml data.csv --target label --llm heuristic
python -m pytest tests/test_service.py -q        # runs the Docker isolation test when the image exists
```
Container runs with: no network, read-only root fs, all caps dropped, non-root, memory/cpu/pids limits, input mounted read-only, only the output dir writable, hard timeout + `docker kill`.
`auto` mode uses Docker when the image exists, else **local** mode (rlimits only: memory, CPU, file size; NO network or filesystem isolation). Which one ran is written to `trace.jsonl` and `manifest.json`.

## 4. Run the whole thing in a container
```
docker compose up --build        # API on :8000, sandbox mode local inside the container
```

## 5. Benchmark
```
pip install -r requirements-bench.txt
python benchmarks/run_benchmark.py --llm heuristic                       # offline datasets
python benchmarks/run_benchmark.py --llm none --openml credit-g,blood-transfusion-service-center,diabetes,kc1,phoneme,ilpd,vehicle,segment,steel-plates-fault,qsar-biodeg
```
Same split for every method, holdout scored once. `tabml_cv` = holdout of the model picked by CV (unbiased). Output: `benchmarks/results/results.md`. Caveats: one split per dataset, so on small data differences of ~0.005 are noise. Add repeated splits before making claims.

## 6. Edge latency (Raspberry Pi etc.)
Copy a `.onnx` file to the device, then: `pip install onnxruntime numpy && python edge/latency.py model.onnx --runs 500`

## Output of a run (`runs/<id>/`)
`leaderboard.json`, `models/*.onnx`, `report.md`, `comparison_plot.png`, `profile.json`, `agent_log.json` (agents), `trace.jsonl`, `manifest.json`.

## Using an exported model
```python
import onnxruntime as ort, numpy as np
s = ort.InferenceSession("models/logreg.onnx")
# one input per column, shape (n,1): float32 for numbers, str for categories
out = s.run(None, {"age": np.array([[40]], np.float32), "city": np.array([["a"]])})
```

## How it works
1. Polars load, profile; drop constant, id-like and single-feature-leaky columns (listed in `profile.json`).
2. Seeded split: dev 80% / locked holdout 20%. Numeric columns are rounded to float32 (ONNX reads float32; without this, tree splits flip on unseen rows and parity fails).
3. Baselines with defaults, 5-fold CV on dev. Classification: logreg, naive Bayes, decision tree, random forest, extra trees, gradient boosting, HistGB, LightGBM, XGBoost, kNN, SVM. Regression: linear, ridge, decision tree, random forest, extra trees, gradient boosting, HistGB, LightGBM, XGBoost, kNN, SVR. SVM is skipped above 5,000 dev rows and kNN above 30,000 (slow training / ONNX file carries the training data). Any model whose ONNX output differs from sklearn is not offered (seen: kNN regression on data with many tied distances).
4. Agents (only with `--llm`): EDA agent -> Modeling agent -> train in sandbox -> Critic, loop max 4.
   - Agents output a **declarative spec** (model family, clipped hyperparameters, interaction pairs, bins, dropped columns), never code. Reason: features must live inside the ONNX graph, so only ops with ONNX converters are allowed.
   - Code decides everything that matters: spec validation, training, all metrics, gates, stop rules. The LLM only proposes and writes the feedback text.
   - Critic gates (dev CV only): beats best baseline CV, fold std <= 3x baseline, stop when an iteration gains < 0.2%. Train-vs-CV gap is recorded, not gated (trees always have a big gap; CV already prices in overfitting).
   - Holdout is never written to the sandbox and never shown to an agent.
5. Candidates ranked by dev CV (holdout scored once each, reported only, never used to pick); top-K exported with preprocessing inside the graph.
6. Parity: ONNX vs sklearn on up to 1000 rows. Fail = file deleted, model not offered.
7. Latency (1 row, 1 CPU thread, p50/p95), size, Pareto flag, plot, report. LLM-written reports are checked: any number not found in the logged facts causes a rewrite, then a fallback to a template.

## Built vs planned (honest)
| Item | Status |
|---|---|
| Phase 1 core, ONNX parity/latency/size/Pareto | built, tested |
| Async API, SSE, downloads, metrics | built, tested (TestClient, one real run) |
| Job queue | **thread pool + files, not Redis/Arq** (no extra services to install). One process only. |
| Sandbox: local rlimits | built, tested (loop, memory, file size) |
| Sandbox: Docker | built, **not run anywhere** (no Docker daemon where I built it). Test before trusting. |
| LangGraph agents | built; tested with the offline heuristic and a scripted hostile LLM (clipping, budget, name/column injection) |
| Real LLM backend | **removed**. Slot kept (`BaseLLM`), nothing ships. Agents = offline fixed search. |
| Agents emit code | **no, declarative specs** (see above) |
| Post-feature-engineering leakage re-check | **not built** (leakage checked once, before split) |
| Ablations critic on/off, locked-holdout vs CV-only critic | **not built**. Benchmark compares baselines vs agents only |
| TabPFN baseline | **not included** (FLAML is) |
| INT8 | tried, but classic tree/linear ONNX ops are not quantizable, so it reports "not applicable". Not a real feature for these models. |
| Langfuse tracing | **not built**; `trace.jsonl` instead |
| Pi latency numbers | script provided, **not measured** |
| Public deploy | **not done** (Dockerfile + compose provided) |
| 10+ dataset benchmark | script ready, **only 3 offline datasets run**; OpenML path never executed |

Known limits: top-K is picked by dev CV, so holdout stays an unbiased check (small holdouts are noisy, ~0.01). ISO date columns are split into parts; other date formats and list columns are dropped. Tested only on small datasets.
