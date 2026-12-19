"""Async job API. Run:  uvicorn tabml.api:app --port 8000

Jobs run in a small thread pool (TABML_WORKERS, default 1). State lives in <runs>/<job_id>/job.json,
so status and artifacts survive a restart (jobs that were running at restart are marked failed).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse

from . import data, export, inspector, models, pipeline
from .llm import make_llm

ID_RE = re.compile(r"^[0-9a-f]{12}$")
MAX_PREDICT_ROWS = 20000
EXTS = {".csv", ".parquet", ".jsonl", ".ndjson"}


def create_app(runs_dir: str | Path | None = None) -> FastAPI:
    runs = Path(runs_dir or os.environ.get("TABML_RUNS_DIR", "runs")).resolve()
    runs.mkdir(parents=True, exist_ok=True)
    max_mb = int(os.environ.get("TABML_MAX_UPLOAD_MB", 100))
    pool = ThreadPoolExecutor(max_workers=int(os.environ.get("TABML_WORKERS", 1)))
    lock = threading.Lock()
    stats = {"jobs_total": 0, "jobs_failed": 0, "seconds_total": 0.0}
    app = FastAPI(title="tabml", version="0.2.0", description="Upload tabular data, get a leaderboard and top-K ONNX models.")

    def jpath(jid: str) -> Path:
        if not ID_RE.match(jid):
            raise HTTPException(404, "unknown job")
        return runs / jid

    def read_job(jid: str) -> dict:
        f = jpath(jid) / "job.json"
        if not f.exists():
            raise HTTPException(404, "unknown job")
        return json.loads(f.read_text())

    def write_job(jid: str, **upd) -> dict:
        with lock:
            f = runs / jid / "job.json"
            j = json.loads(f.read_text()) if f.exists() else {}
            j.update(upd)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(j, indent=2))
            tmp.replace(f)
            return j

    for f in runs.glob("*/job.json"):  # restart recovery
        j = json.loads(f.read_text())
        if j.get("status") in ("queued", "running"):
            write_job(f.parent.name, status="failed", error="server restarted while job was active")

    def work(jid: str, upload: Path, p: dict):
        t = time.time()
        write_job(jid, status="running", started=t)
        counts = {"events": 0}

        def on_event(rec):
            counts["events"] += 1
            extra = {}
            if rec["event"] in ("agent_eda", "agent_critic") and "usage" in rec:
                extra["llm_usage"] = rec["usage"]
            if rec["event"] == "agent_critic":
                extra["iteration"] = rec["iteration"]
            write_job(jid, last_event=rec["event"], events=counts["events"], **extra)

        try:
            llm = make_llm(p["llm"], max_calls=p["max_llm_calls"], max_cost_usd=p["max_cost_usd"])
            res = pipeline.run(str(upload), p["target"], task=p["task"], metric=p["metric"], top_k=p["top_k"], quantize=p["quantize"],
                               llm=llm, max_iterations=p["max_iterations"], time_budget_s=p["time_budget_s"], run_dir=runs / jid, on_event=on_event,
                               drop=p.get("drop") or None)
            write_job(jid, status="done", finished=time.time(), recommended=res["recommended"])
        except Exception as e:  # noqa: BLE001
            write_job(jid, status="failed", finished=time.time(), error=f"{type(e).__name__}: {str(e)[:500]}")
            stats["jobs_failed"] += 1
        stats["jobs_total"] += 1
        stats["seconds_total"] += time.time() - t

    def upath(fid: str) -> Path:
        if not ID_RE.match(fid):
            raise HTTPException(404, "unknown file")
        d = runs / "_uploads" / fid
        f = next(iter(d.glob("data.*")), None) if d.is_dir() else None
        if f is None:
            raise HTTPException(404, "unknown file")
        return f

    async def save_upload(file: UploadFile, dest: Path):
        ext = Path(file.filename or "").suffix.lower()
        if ext not in EXTS:
            raise HTTPException(400, f"unsupported file type {ext!r}; use .csv, .parquet or .jsonl")
        dest.mkdir(parents=True, exist_ok=True)
        up, size = dest / f"data{ext}", 0
        with open(up, "wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > max_mb * 1024 * 1024:
                    out.close()
                    up.unlink()
                    raise HTTPException(413, f"file larger than {max_mb} MB")
                out.write(chunk)
        return up

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")

    @app.post("/v1/inspect")
    async def inspect_file(file: UploadFile = File(...)):
        fid = uuid.uuid4().hex[:12]
        up = await save_upload(file, runs / "_uploads" / fid)
        try:
            info = await asyncio.to_thread(inspector.inspect, up)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"could not read file: {type(e).__name__}: {str(e)[:200]}")
        return {"file_id": fid, "filename": file.filename, **info}

    @app.get("/v1/inspect/{fid}/leak")
    async def inspect_leak(fid: str, target: str = Query(...)):
        try:
            return await asyncio.to_thread(inspector.leak_scores, upath(fid), target)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/v1/experiments/run", status_code=202)
    async def run(file: UploadFile | None = File(None), file_id: str | None = Form(None), target: str = Form(...),
                  task: str | None = Form(None), metric: str | None = Form(None), drop: str | None = Form(None),
                  top_k: int = Form(3), quantize: bool = Form(False), llm: str = Form("none"), max_iterations: int = Form(4),
                  max_llm_calls: int = Form(40), max_cost_usd: float | None = Form(None), time_budget_s: float | None = Form(None)):
        if task not in (None, "classification", "regression"):
            raise HTTPException(400, "task must be classification or regression")
        if metric is not None and metric not in models.METRICS:
            raise HTTPException(400, f"metric must be one of {models.METRICS}")
        if llm not in ("none", "heuristic"):
            raise HTTPException(400, "llm must be none or heuristic")
        if (file is None) == (file_id is None):
            raise HTTPException(400, "send exactly one of: file, file_id")
        drops: list[str] = []
        if drop:
            try:
                drops = json.loads(drop)
            except json.JSONDecodeError:
                raise HTTPException(400, "drop must be a JSON array of column names")
            if not isinstance(drops, list) or not all(isinstance(x, str) for x in drops):
                raise HTTPException(400, "drop must be a JSON array of column names")
        jid = uuid.uuid4().hex[:12]
        d = runs / jid
        d.mkdir(parents=True)
        if file is not None:
            tmp = await save_upload(file, d)
            up, fname = tmp.rename(d / f"upload{tmp.suffix}"), file.filename
        else:
            src = upath(file_id)
            up = d / f"upload{src.suffix}"
            shutil.copyfile(src, up)
            fname = src.name
        params = dict(target=target, task=task, metric=metric, top_k=top_k, quantize=quantize, llm=llm, max_iterations=max_iterations,
                      max_llm_calls=max_llm_calls, max_cost_usd=max_cost_usd, time_budget_s=time_budget_s, drop=drops)
        write_job(jid, job_id=jid, status="queued", created=time.time(), params=params, filename=fname)
        pool.submit(work, jid, up, params)
        return {"job_id": jid, "status": "queued"}

    @app.get("/v1/experiments/{jid}")
    def status(jid: str):
        return read_job(jid)

    @app.get("/v1/experiments/{jid}/events")
    async def events(jid: str):
        trace = jpath(jid) / "trace.jsonl"
        read_job(jid)

        async def gen():
            pos = 0
            while True:
                done = read_job(jid)["status"] in ("done", "failed")
                if trace.exists():
                    with open(trace) as f:
                        f.seek(pos)
                        for line in f:
                            if line.endswith("\n"):
                                yield f"data: {line.strip()}\n\n"
                                pos += len(line.encode())
                if done:
                    yield f"event: end\ndata: {json.dumps({'status': read_job(jid)['status']})}\n\n"
                    return
                await asyncio.sleep(0.5)
        return StreamingResponse(gen(), media_type="text/event-stream")

    def need_done(jid: str) -> Path:
        d, j = jpath(jid), read_job(jid)
        if j["status"] != "done":
            raise HTTPException(409, f"job is {j['status']}" + (f": {j.get('error')}" if j["status"] == "failed" else ""))
        return d

    @app.get("/v1/experiments/{jid}/leaderboard")
    def leaderboard(jid: str, objective: str | None = Query(None, pattern="^(accuracy|speed|size)$")):
        res = json.loads((need_done(jid) / "leaderboard.json").read_text())
        if objective:
            res["recommended_model_id"] = res["recommended"][objective]
        return res

    @app.get("/v1/experiments/{jid}/models/{model_id}")
    def model(jid: str, model_id: str):
        res = json.loads((need_done(jid) / "leaderboard.json").read_text())
        row = next((r for r in res["leaderboard"] if r["model_id"] == model_id), None)  # lookup, never build a path from user input
        if not row or not row["offered"]:
            raise HTTPException(404, "model not offered (not exported, or failed parity)")
        return FileResponse(runs / jid / "models" / row["onnx_file"], media_type="application/octet-stream", filename=row["onnx_file"])

    @app.get("/v1/experiments/{jid}/report")
    def report(jid: str):
        return PlainTextResponse((need_done(jid) / "report.md").read_text(), media_type="text/markdown")

    @app.get("/v1/experiments/{jid}/plot")
    def plot(jid: str):
        f = need_done(jid) / "comparison_plot.png"
        if not f.exists():
            raise HTTPException(404, "no plot (no offered models)")
        return FileResponse(f, media_type="image/png")

    @app.get("/v1/runs")
    def list_runs(limit: int = Query(30, ge=1, le=100)):
        """Past runs, newest first (reads each run's job.json)."""
        out = []
        for f in runs.glob("*/job.json"):
            try:
                j = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            row = {"job_id": j.get("job_id"), "status": j.get("status"), "created": j.get("created"), "filename": j.get("filename"),
                   "target": (j.get("params") or {}).get("target")}
            lb = f.parent / "leaderboard.json"
            if j.get("status") == "done" and lb.exists():
                try:
                    r = json.loads(lb.read_text())
                    row.update(metric=r.get("metric"), best=r.get("best_by_cv"), task=r.get("task"),
                               best_cv=next((x["cv_score"] for x in r["leaderboard"] if x["model_id"] == r.get("best_by_cv")), None))
                except (OSError, json.JSONDecodeError):
                    pass
            out.append(row)
        out.sort(key=lambda r: r.get("created") or 0, reverse=True)
        return out[:limit]

    @app.get("/v1/experiments/{jid}/schema")
    def schema(jid: str):
        return json.loads((need_done(jid) / "schema.json").read_text())

    @app.post("/v1/experiments/{jid}/predict")
    async def predict(jid: str, model_id: str = Form(...), file: UploadFile = File(...)):
        """Score new rows with an exported ONNX model. Same file format as training; the target column is not needed."""
        d = need_done(jid)
        lb = json.loads((d / "leaderboard.json").read_text())
        row = next((r for r in lb["leaderboard"] if r["model_id"] == model_id), None)
        if not row or not row["offered"]:
            raise HTTPException(404, "model not offered")
        sch = json.loads((d / "schema.json").read_text())
        tmpd = d / "_predict"
        up = await save_upload(file, tmpd)

        def score_rows():
            import onnxruntime as ort
            df = data.apply_dates(data.load(up), sch["date_columns"])
            miss = [c for c in sch["features"] if c not in df.columns]
            if miss:
                raise ValueError(f"missing columns: {miss}")
            if df.height > MAX_PREDICT_ROWS:
                raise ValueError(f"too many rows ({df.height}); limit {MAX_PREDICT_ROWS}")
            try:
                X = models.to_frame(df, sch["features"], sch["num_cols"], sch["cat_cols"])
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"a numeric column has non-numeric values ({type(e).__name__})")
            sess = export._session(d / "models" / row["onnx_file"])
            res = sess.run(None, export.onnx_inputs(X, sch["num_cols"], sch["cat_cols"]))
            if sch["task"] == "classification":
                proba = np.asarray(res[1])
                labels = [sch["classes"][i] for i in proba.argmax(axis=1)]
                return {"task": "classification", "classes": sch["classes"], "prediction": labels, "probability": np.round(proba, 5).tolist()}
            return {"task": "regression", "prediction": np.round(np.asarray(res[0]).ravel().astype(float), 5).tolist()}

        try:
            return await asyncio.to_thread(score_rows)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"could not score this file: {type(e).__name__}: {str(e)[:200]}")
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)

    @app.get("/v1/experiments/{jid}/trace")
    def trace_file(jid: str):
        read_job(jid)
        f = jpath(jid) / "trace.jsonl"
        if not f.exists():
            raise HTTPException(404, "no trace yet")
        return FileResponse(f, media_type="application/x-ndjson")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        by = {}
        for f in runs.glob("*/job.json"):
            s = json.loads(f.read_text()).get("status", "?")
            by[s] = by.get(s, 0) + 1
        L = ["# TYPE tabml_jobs gauge"] + [f'tabml_jobs{{status="{k}"}} {v}' for k, v in sorted(by.items())]
        L += ["# TYPE tabml_jobs_finished_total counter", f"tabml_jobs_finished_total {stats['jobs_total']}",
              "# TYPE tabml_jobs_failed_total counter", f"tabml_jobs_failed_total {stats['jobs_failed']}",
              "# TYPE tabml_job_seconds_total counter", f"tabml_job_seconds_total {stats['seconds_total']:.2f}"]
        return "\n".join(L) + "\n"

    return app


app = create_app()
