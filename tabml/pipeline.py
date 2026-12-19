"""Full run: data -> baselines -> (agents) -> CV ranking -> top-K ONNX -> leaderboard + plot + report."""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import polars as pl
import sklearn
from sklearn.preprocessing import LabelEncoder

from . import insight, __version__, data, export, models, report, sandbox
from .llm import BaseLLM

PARITY_ROWS = 1000


class Trace:
    """Append-only event log (trace.jsonl). Optional callback lets the API follow progress."""

    def __init__(self, path: Path, on_event: Callable[[dict], None] | None = None):
        self.path, self.t0, self.on_event = path, time.perf_counter(), on_event

    def log(self, event: str, **fields):
        rec = {"t": round(time.perf_counter() - self.t0, 3), "event": event, **fields}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        if self.on_event:
            self.on_event(rec)


def pareto_flags(rows: list[dict]) -> None:
    """Mark offered models not beaten on all of: score (higher), latency (lower), size (lower)."""
    offered = [r for r in rows if r["offered"]]
    for r in rows:
        r["pareto_optimal"] = False
    for r in offered:
        dominated = any(
            o is not r and o["_s"] >= r["_s"] and o["latency_ms_p50"] <= r["latency_ms_p50"] and o["onnx_size_kb"] <= r["onnx_size_kb"]
            and (o["_s"] > r["_s"] or o["latency_ms_p50"] < r["latency_ms_p50"] or o["onnx_size_kb"] < r["onnx_size_kb"])
            for o in offered)
        r["pareto_optimal"] = not dominated


def recommend(leaderboard: list[dict], objective: str) -> str | None:
    """Pick one offered model by accuracy | speed | size."""
    offered = [r for r in leaderboard if r["offered"]]
    if not offered:
        return None
    key = {"accuracy": lambda r: -r["cv_score"] * (1 if r.get("higher_is_better", True) else -1),
           "speed": lambda r: r["latency_ms_p50"], "size": lambda r: r["onnx_size_kb"]}
    if objective not in key:
        raise ValueError("objective must be accuracy, speed or size")
    return min(offered, key=key[objective])["model_id"]


def run(path: str, target: str, out_dir: str = "runs", task: str | None = None, metric: str | None = None,
        top_k: int = 3, keep_flagged: bool = False, folds: int = 5, quantize: bool = False,
        llm: BaseLLM | None = None, max_iterations: int = 4, time_budget_s: float | None = None,
        sandbox_mode: str | None = None, run_dir: str | Path | None = None, on_event: Callable[[dict], None] | None = None,
        drop: list[str] | None = None) -> dict:
    """llm=None -> baselines only (no agents). llm=<BaseLLM> -> agents run after baselines."""
    top_k = max(1, min(int(top_k), 5))
    max_iterations = max(1, min(int(max_iterations), 4))
    started = datetime.now(timezone.utc)
    deadline = time.time() + time_budget_s if time_budget_s else None
    expired = lambda: deadline is not None and time.time() > deadline  # noqa: E731
    run_dir = Path(run_dir) if run_dir else Path(out_dir) / f"{started:%Y%m%d-%H%M%S}-{Path(path).stem}"
    run_dir.mkdir(parents=True, exist_ok=True)
    trace = Trace(run_dir / "trace.jsonl", on_event)

    dev, hold, features, task, prof = data.prepare(path, target, task, keep_flagged, drop)
    trace.log("data_prepared", task=task, n_dev=dev.height, n_holdout=hold.height, dropped=prof["dropped_columns"])

    if prof["leakage"]["warn"]:
        trace.log("leakage_warning", columns=prof["leakage"]["warn"])
    num_cols, cat_cols = models.split_columns(dev, features)
    X_dev, X_hold = (models.to_frame(d, features, num_cols, cat_cols) for d in (dev, hold))
    classes = None
    if task == "classification":
        enc = LabelEncoder().fit(dev[target].cast(pl.String).to_numpy())
        y_dev, y_hold = (enc.transform(d[target].cast(pl.String).to_numpy()) for d in (dev, hold))
        classes = enc.classes_.tolist()
        if len(classes) < 2:
            raise ValueError("Target has fewer than 2 classes")
    else:
        y_dev, y_hold = dev[target].to_numpy().astype(float), hold[target].to_numpy().astype(float)
    auto = prof["auto"]
    metric = metric or data.default_metric(task, len(classes or []), auto.get("minority_fraction"))
    balanced = bool(auto.get("balanced_weights"))
    pos_weight = 1.0
    if balanced and classes and len(classes) == 2:
        pos_weight = float((y_dev == 0).sum() / max((y_dev == 1).sum(), 1))
    cat_levels = models.cat_levels_from(X_dev, cat_cols) if cat_cols else None
    auto.update(metric=metric, cat_levels_capped={c: len(v) for c, v in (cat_levels or {}).items()})
    trace.log("auto_profile", **{k: v for k, v in auto.items() if k != "cat_levels_capped"})
    sgn = models.sign(metric)
    prof["metric"], prof["classes"] = metric, classes
    (run_dir / "profile.json").write_text(json.dumps(prof, indent=2, default=str))

    rows, fitted = [], {}

    def add_row(name, pipe_fit, cv_mean, cv_std, secs, source, spec=None):
        pred, proba = models.predict(pipe_fit, X_hold, task)  # holdout scored once per candidate, for reporting only
        hs = models.score(metric, y_hold, pred, proba)
        fitted[name] = pipe_fit
        rows.append({"model_id": name, "source": source, "cv_score": round(cv_mean, 5), "cv_std": round(cv_std, 5), "holdout_score": round(hs, 5),
                     "train_seconds": round(secs, 3), "higher_is_better": sgn == 1, "_s": cv_mean * sgn, **({"spec": spec} if spec else {})})
        trace.log("candidate_scored", model=name, source=source, cv=cv_mean, holdout=hs)

    # 1) baselines
    for name, pipe in models.candidates(task, num_cols, cat_cols, dev.height, balanced, pos_weight, cat_levels, bool(auto.get("log_target_variants"))).items():
        if expired():
            rows.append({"model_id": name, "source": "baseline", "cv_score": None, "cv_std": None, "holdout_score": None, "train_seconds": None,
                         "higher_is_better": sgn == 1, "_s": float("-inf"), "error": "skipped: time budget"})
            continue
        try:
            cv_mean, cv_std = models.cross_validate(pipe, X_dev, y_dev, task, metric, folds)
            fit, secs = models.fit_timed(pipe, X_dev, y_dev)
            add_row(name, fit, cv_mean, cv_std, secs, "baseline")
        except Exception as e:  # noqa: BLE001
            trace.log("candidate_failed", model=name, error=str(e)[:300])
            rows.append({"model_id": name, "source": "baseline", "cv_score": None, "cv_std": None, "holdout_score": None, "train_seconds": None,
                         "higher_is_better": sgn == 1, "_s": float("-inf"), "error": f"{type(e).__name__}: {str(e)[:200]}"})

    # 2) agents (optional). They see dev CV only; the holdout never leaves this process.
    agent_info = None
    baselines_cv = {r["model_id"]: {"cv_score": r["cv_score"], "cv_std": r["cv_std"]} for r in rows if r["cv_score"] is not None}
    if llm is not None and baselines_cv and not expired():
        from . import agents
        mode = sandbox.resolve_mode(sandbox_mode)
        trace.log("agents_start", llm=llm.name, sandbox=mode, max_iterations=max_iterations,
                  warning=None if mode == "docker" else sandbox.local_note())
        ctx = agents.AgentContext(run_dir=run_dir, dev=X_dev, y=y_dev, features=features, num_cols=num_cols, cat_cols=cat_cols, task=task,
                                  metric=metric, folds=folds, llm=llm, baselines=baselines_cv, trace=trace, sandbox_mode=mode,
                                  max_iterations=max_iterations, deadline=deadline)
        agent_info = agents.run_agents(ctx)
        for h in agent_info["accepted"]:
            add_row(h["name"], h["pipeline"], h["cv_mean"], h["cv_std"], 0.0, "agent", spec={k: h[k] for k in ("model", "params", "interactions", "bin_columns", "drop_columns")})
        trace.log("agents_done", tried=len(agent_info["history"]), accepted=len(agent_info["accepted"]), usage=agent_info["usage"])

    rows.sort(key=lambda r: r["_s"], reverse=True)
    for i, r in enumerate(rows, 1):
        r["rank"] = i

    # 3) export top-K by CV score (holdout is reported, never used to pick); parity, latency, size
    X_all = pd.concat([X_dev, X_hold], ignore_index=True)
    X_parity = X_all.sample(min(PARITY_ROWS, len(X_all)), random_state=data.SEED)
    X_row = X_hold.iloc[[0]]
    for r in rows:
        r.update(onnx_exported=False, onnx_exportable=None, parity_passed=None, onnx_file=None, onnx_size_kb=None,
                 latency_ms_p50=None, latency_ms_p95=None, parity_max_abs_diff=None, export_error=None)
        if r["rank"] <= top_k and r["model_id"] in fitted:
            f = run_dir / "models" / f"{r['model_id']}.onnx"
            res = export.export_one(fitted[r["model_id"]], X_parity, X_row, num_cols, cat_cols, task, f)
            r.update(res, onnx_exported=True)
            trace.log("onnx_exported", model=r["model_id"], exportable=res["onnx_exportable"], parity=res["parity_passed"], error=res["export_error"])
        r["offered"] = bool(r["onnx_exported"] and r["onnx_exportable"] and r["parity_passed"])
        if r["onnx_exported"] and r["onnx_exportable"] and not r["parity_passed"] and r["onnx_file"]:
            (run_dir / "models" / r["onnx_file"]).unlink(missing_ok=True)  # parity failed: do not hand out a wrong model
            r["onnx_file"] = None
        if quantize and r["offered"]:
            r.update(export.try_int8(run_dir / "models" / r["onnx_file"], run_dir / "models" / f"{r['model_id']}_int8.onnx"))
            trace.log("int8", model=r["model_id"], result=r["int8"])

    pareto_flags(rows)
    recs = {o: recommend(rows, o) for o in ("accuracy", "speed", "size")}
    cv_ok = [r for r in rows if r["cv_score"] is not None]
    best_cv = max(cv_ok, key=lambda r: r["cv_score"] * sgn)["model_id"] if cv_ok else None
    for r in rows:
        r.pop("_s")
    pick = recs["accuracy"] or best_cv
    ins = None
    if pick in fitted and not expired():
        try:
            ins = insight.build(pick, fitted[pick], X_dev, y_dev, X_hold, y_hold, task, metric, classes)
        except Exception as e:  # noqa: BLE001  (diagnostics must never fail a run)
            trace.log("insight_failed", error=f"{type(e).__name__}: {str(e)[:200]}")
    result = {"task": task, "metric": metric, "higher_is_better": sgn == 1, "classes": classes, "recommended": recs,
              "best_by_cv": best_cv, "leak_warnings": prof["leakage"]["warn"], "dropped_columns": prof["dropped_columns"], "auto": auto, "insight": ins, "leaderboard": rows}
    (run_dir / "schema.json").write_text(json.dumps({"task": task, "target": target, "classes": classes, "features": features, "num_cols": num_cols,
                                                      "cat_cols": cat_cols, "date_columns": prof["date_columns"], "metric": metric}, indent=2))
    (run_dir / "leaderboard.json").write_text(json.dumps(result, indent=2))
    plot_ok = report.plot(rows, metric, run_dir / "comparison_plot.png")

    facts = {"task": task, "metric": metric, "higher_is_better": sgn == 1, "n_dev": dev.height, "n_holdout": hold.height,
             "dropped_columns": prof["dropped_columns"], "leaderboard": [{k: r.get(k) for k in ("rank", "model_id", "cv_score", "holdout_score", "latency_ms_p50", "onnx_size_kb", "offered", "source")} for r in rows],
             "recommended": recs, "best_by_cv": best_cv,
             **({"agents": {"tried": len(agent_info["history"]), "accepted": len(agent_info["accepted"]), "usage": agent_info["usage"]}} if agent_info else {})}
    report_mode = report.build(facts, llm, run_dir / "report.md", trace)

    (run_dir / "manifest.json").write_text(json.dumps({
        "tabml": __version__, "created_utc": started.isoformat(), "seed": data.SEED, "dataset": str(path),
        "dataset_sha256": data.file_hash(path), "target": target, "top_k": top_k, "cv_folds": folds, "quantize": quantize,
        "llm": llm.usage() if llm else None, "sandbox": sandbox.resolve_mode(sandbox_mode) if llm else None, "report_mode": report_mode,
        "time_budget_s": time_budget_s, "elapsed_s": round(time.perf_counter() - trace.t0, 2),
        "parity": {"atol": export.PARITY_ATOL, "rtol": export.PARITY_RTOL, "rows": len(X_parity)},
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "polars": pl.__version__, "onnxruntime": export.ort.__version__},
    }, indent=2))
    trace.log("done", offered=[r["model_id"] for r in rows if r["offered"]], plot=plot_ok)
    result["run_dir"] = str(run_dir)
    return result
