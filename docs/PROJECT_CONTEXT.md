> Update (Dec 2026): this file is the original plan. Gemini was removed; the agent loop now runs on an offline fixed search, not an LLM. See README for what is built.

# Multi-Agent Tabular ML & Benchmarking API (Edge-Ready)

## One line
Upload tabular dataset + target. Agents (EDA, Feature/Modeling, Critic) build and benchmark models. API returns a leaderboard plus top-K ONNX models, each with measured score, latency and size, so user picks the model that fits their device.

## Why this is not a copy (prior art summary)
Similar projects exist. Checked repos and papers (Dec 2026). Our edge is execution and measured evidence, not the agent idea.

| Project | What it uses | What it lacks (from its own README) |
|---|---|---|
| ML-Research-Agent (abhinav77071) | LangGraph, LightGBM, XGBoost, Optuna, MLflow, Streamlit, whitelisted transforms, report grounding check | Export is `model.joblib` only. No REST API, no ONNX, no sandbox. 3 small datasets. Own ablation: critic loop hurt on diabetes (-0.4 pp avg) because repeated tries overfit CV folds. Authors list repeated CV or separate validation split as next step |
| ycz425/automl | FastAPI, LangGraph, Gemini, React, Firestore, Qdrant research agent, LangSmith evals, Evidently drift, champion/challenger retrain | Output is generated `train.py`/`predict.py`, not portable model files. No AutoML benchmark shown. Cloud-coupled (Firestore, Qdrant, Gemini) |
| DeepAuto-AI/automl-agent (ICML 2025) | Multi-agent, Prompt Agent via vLLM + LoRA Mixtral or OpenAI, many modalities | Notebook-driven, writes a `.py` file. No API, no deploy path. License CC BY-NC (no commercial use, do not copy code) |
| DS_AGENT (gyan16) | LangGraph, Critic for leakage, Docker no-network sandbox, MCP tools, AutoML benchmarking, audit record | README says early stage (single-agent core loop). Read from summary only |
| AutoML-Agent (PrathishaRamMohan) | Six LangGraph agents, leakage check, human approval, SQLite checkpointer, Groq LLaMA | Tabular only, rule-based routing. Read from summary only |
| AutoKaggle (paper, ICLR 2025) | Phase-based agents, unit tests, verified tool library | Kaggle-competition focus, not a serving API |
| AutoGluon-Tabular (paper) | Strong stacking AutoML | The baseline to beat or honestly lose to |

Gap shared by all above: none ship portable ONNX models with measured latency/size, none let user pick from a speed/size/accuracy tradeoff, none fix the critic-overfits-CV problem with a locked holdout.

## Our additions (what makes it different)
1. **Edge-aware leaderboard.** Top-K models exported to ONNX. Each entry has holdout score, CPU latency p50/p95, ONNX size, and `onnx_exportable`. Pareto front (score vs latency vs size) marked.
2. **ONNX parity test.** Per exported model, ONNX vs sklearn output on 1000 rows, tolerance 1e-5. Fails = model not offered.
3. **Optional INT8 quantization.** Report accuracy drop and latency gain. Targets Raspberry Pi / Hailo-class devices.
4. **Locked holdout, separate validation fold for critic.** Fixes the documented overfit-to-CV failure in prior work. Holdout scored once per candidate.
5. **Code-only critic gates.** Pass/fail from plain code (baseline margin, fold variance, train/holdout gap, leakage). LLM only explains failures and proposes fixes.
6. **Hardened sandbox with escape tests.** Docker per run, no network, CPU/mem/time limits, read-only data. Test suite proves limits hold.
7. **Async job API.** `job_id`, status, SSE events, downloadable artifacts. Not a notebook or Streamlit-only app.
8. **Large honest benchmark.** 10+ OpenML datasets vs LightGBM, FLAML or AutoGluon, and a tabular foundation model baseline (e.g. TabPFN). Report wins and losses, time, tokens, cost, failure rate, plus agent on/off ablation.
9. **Report grounding check (borrowed).** Every number in generated report must match logged metrics, else rewritten.
10. **Prompt-injection safety.** Column names and cell values treated as untrusted text, never instructions.
11. **Provider-agnostic LLM (borrowed).** Fallback chain and local model option (Ollama), so run cost is bounded.

## Problem
Building and comparing tabular ML models is manual: profile data, check leakage, engineer features, train many models, compare, export. This API automates it, benchmarks the result against baselines, and hands back models ready to deploy on a chosen device.

## Goals
- Dataset in, ranked and deployable models out.
- Honest benchmark vs baselines and AutoML.
- Every ONNX model standalone (preprocessing inside graph).
- Safe execution of LLM-generated code.
- Full traceability and reproducibility.

## Non-goals
- Images, text, audio. Tabular only.
- Deep learning. Classic ML and boosting (plus optional TabPFN baseline).
- Hosting or serving exported models.
- Multi-user auth, billing, chat UI.

## Inputs
| Field | Notes |
|---|---|
| file | `.csv`, `.parquet`, `.jsonl` |
| target | target column (required) |
| task_type | `classification` or `regression` (auto-detect, echoed back for confirmation) |
| metric | e.g. `roc_auc`, `f1`, `rmse` (default per task) |
| time_budget_s | hard wall-clock cap |
| max_cost_usd | LLM spend cap |
| top_k | models to export (default 3, max 5) |
| quantize | bool, add INT8 variants |

## Outputs
- `leaderboard.json`: all models ranked. Per model: `model_id`, CV score, holdout score, train time, latency p50/p95, ONNX size, `onnx_exportable`, `parity_passed`, `pareto_optimal`, quantized variant stats.
- `models/<model_id>.onnx` (+ `_int8.onnx` if requested): preprocessing inside.
- `DatasetProfile.json`: EDA and leakage findings.
- `report.md`: grounded run report.
- `comparison_plot.png`: score vs latency vs size.
- `trace.jsonl`: every agent step, tool call, error, tokens, cost.
- `manifest.json`: seed, library versions, config, dataset hash, LLM model.

User chooses model. Hint: `?objective=accuracy|speed|size` returns a recommended `model_id`.

## Flow
```
POST /v1/experiments/run  ->  job_id
  1. Data & EDA Agent (Polars)
       -> clean_dataset.parquet (ZSTD) + DatasetProfile.json
       -> seeded split: train / validation / locked holdout
  2. Feature & Modeling Agent
       -> features (.feather / .npy), candidate models, artifacts
  3. Critic & Debugger Agent
       -> code-only gates on validation fold
       -> status: pass | retry + error fix   (max 4 iterations)
  Export & Benchmark
       -> holdout scoring (once per candidate)
       -> top-K ONNX export, parity test, latency + size, optional INT8
       -> leaderboard.json + Pareto flags
```
Orchestrator: LangGraph with sqlite checkpointer. State: iteration count, error history, metric history, cost.

## Agents and tools
**1. Data & EDA Agent**
- `inspect_dataset_stats()`: types, nulls, cardinality, distributions.
- `check_correlations()`: feature-feature, feature-target.
- `detect_leakage()`: single-feature predictive power, ID-like columns, post-target columns, duplicates across split. Runs before split and after feature engineering.

**2. Feature & Modeling Agent**
- `run_python_sandbox()`: generated code in isolated container. Feature steps limited to whitelisted transforms where possible.
- `save_model_artifact()`: fitted pipeline + metrics.

**3. Critic & Debugger Agent**
- `validate_metrics()`: plain code, no LLM.
- `inspect_traceback()`: reads sandbox errors, proposes fix.
- `generate_comparison_plot()`.

Rule: every number comes from real CV or holdout runs, never from the LLM.

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/experiments/run` | start job, returns `job_id` |
| GET | `/v1/experiments/{id}` | status, iteration, cost so far |
| GET | `/v1/experiments/{id}/events` | SSE progress |
| GET | `/v1/experiments/{id}/leaderboard` | leaderboard JSON |
| GET | `/v1/experiments/{id}/models/{model_id}` | download ONNX |
| GET | `/v1/experiments/{id}/report` | grounded report |
| GET | `/v1/experiments/{id}/trace` | `trace.jsonl` |
| GET | `/health`, `/metrics` | liveness, Prometheus metrics |

Jobs async. Worker via Arq or Celery + Redis.

## Guardrails
- **Holdout lock:** split once, fixed seed. Modeling agent never sees holdout. Critic judges on validation fold only. Ranking by holdout.
- **Leakage:** checked twice (pre-split, post-feature-engineering).
- **Sandbox:** Docker per run. No network. CPU, memory, time limits. Data read-only. Only output dir writable. Escape tests: network call, huge allocation, infinite loop, file read outside mount.
- **ONNX parity:** per model, tolerance 1e-5. Fail = excluded from offer.
- **Caps:** max 4 iterations, time budget, cost budget. Hard stop on any.
- **Non-exportable models:** listed with `onnx_exportable: false`.
- **Injection:** dataset text is data, never instructions.
- **Licensing:** do not copy code from CC BY-NC repos. Borrow ideas only.

## Benchmark plan
- 10+ public datasets (OpenML-CC18, Kaggle tabular), mix of classification and regression, small and mid size.
- Compare: LightGBM default, XGBoost, CatBoost, FLAML or AutoGluon, TabPFN baseline, our pipeline.
- Report per dataset: holdout score, wall time, tokens, cost, iterations, failures.
- Ablations: agents on/off, critic on/off, locked-holdout critic vs CV-only critic (reproduces prior work's overfit finding, then shows fix).
- Edge section: latency p50/p95 on laptop CPU and Raspberry Pi, size, INT8 accuracy drop.
- Publish losses too. Without this table the project is a demo.

## Stack
Python, FastAPI, Pydantic, LangGraph (+ sqlite checkpointer), Polars, scikit-learn, LightGBM, XGBoost, CatBoost, Optuna (optional), skl2onnx / onnxmltools, ONNX Runtime (+ quantization), Docker SDK, Redis + Arq/Celery, Langfuse or MLflow for tracking, pytest, GitHub Actions, uv, ruff. LLM via provider-agnostic wrapper (hosted + Ollama).

## Build phases
1. **No LLM:** Polars loader, profile, leakage heuristics, 3-way seeded split, baselines with CV, leaderboard, ONNX export + parity + latency + size. Works alone. Already beats several prior repos on deployability.
2. **Service:** async FastAPI, worker, Docker, run dir, `trace.jsonl`, `manifest.json`.
3. **Sandbox:** container exec with limits + escape tests.
4. **LangGraph:** three agents, retry edge, max 4 loops, Pydantic tool schemas, code-only critic gates.
5. **Edge extras:** INT8 quantization, Pareto flags, Pi latency run.
6. **Evals:** 10+ datasets, baselines incl. TabPFN, ablations, results table.
7. **Ship:** grounded report, tracing, pytest per tool, CI with small eval, public deploy, README with architecture, trade-offs, results, known failures.

## Done criteria
- CSV upload to leaderboard + top-K ONNX through API only.
- Parity test passes for every offered model.
- Sandbox escape tests pass.
- Benchmark table published (wins and losses) with ablations.
- Edge latency and size numbers measured, not estimated.
- Public URL live, README complete.

## Interview defense points
- How does this differ from ML-Research-Agent, ycz425/automl, AutoML-Agent? (portable ONNX + edge metrics + locked-holdout critic + async API)
- Why agents over plain AutoML? Answer = ablation numbers.
- How is the critic prevented from overfitting validation? (separate fold, holdout locked, code-only gates)
- How is sandbox isolated and how is it tested?
- Cost and latency per run? Failure rate?
