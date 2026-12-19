"""Run tabml on every data file in a folder.

  python -m tabml.batch data_folder
  python -m tabml.batch data_folder --targets targets.json --llm heuristic

targets.json (optional): {"students.csv": {"target": "Depression", "drop": ["Health_condition"]}, "x.csv": "label"}
Files not listed: target is GUESSED (column named target/label/class/y/outcome, else the last column) and marked guessed.
A wrong guess gives a meaningless score, so check the 'guessed' column in the summary.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import data, pipeline
from .cli import _load_env
from .llm import make_llm

EXTS = {".csv", ".parquet", ".jsonl", ".ndjson"}
TARGET_NAMES = ("target", "label", "class", "y", "outcome")


def guess_target(path: Path) -> str:
    cols = data.load(path).columns
    low = {c.lower(): c for c in cols}
    return next((low[n] for n in TARGET_NAMES if n in low), cols[-1])


def main(argv=None):
    _load_env()
    ap = argparse.ArgumentParser(prog="tabml.batch")
    ap.add_argument("folder")
    ap.add_argument("--targets", help="json file mapping file name -> target (or {target, drop})")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--llm", default="none", choices=["none", "heuristic"])
    ap.add_argument("--max-llm-calls", type=int, default=40)
    ap.add_argument("--time-budget", type=float, default=None, help="seconds per dataset")
    ap.add_argument("--sandbox", choices=["auto", "docker", "local"], default=None)
    a = ap.parse_args(argv)

    cfg = json.loads(Path(a.targets).read_text()) if a.targets else {}
    files = sorted(f for f in Path(a.folder).iterdir() if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No .csv/.parquet/.jsonl files in {a.folder}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files:
        entry = cfg.get(f.name)
        guessed = entry is None
        try:
            if isinstance(entry, str):
                target, drop = entry, None
            elif isinstance(entry, dict):
                target, drop = entry["target"], entry.get("drop")
            else:
                target, drop = guess_target(f), None
            print(f"== {f.name}  target={target}{' (GUESSED)' if guessed else ''}", flush=True)
            t = time.time()
            llm = make_llm(a.llm, max_calls=a.max_llm_calls)
            res = pipeline.run(str(f), target, str(out), top_k=a.top_k, llm=llm, time_budget_s=a.time_budget, sandbox_mode=a.sandbox, drop=drop)
            best = next(r for r in res["leaderboard"] if r["model_id"] == res["best_by_cv"])
            rows.append({"file": f.name, "target": target, "guessed": guessed, "task": res["task"], "metric": res["metric"], "best_by_cv": best["model_id"],
                         "cv": best["cv_score"], "holdout": best["holdout_score"], "offered": sum(r["offered"] for r in res["leaderboard"]),
                         "leak_warnings": ",".join(w["column"] for w in res["leak_warnings"]), "seconds": round(time.time() - t, 1), "run_dir": res["run_dir"], "error": ""})
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the batch
            print(f"   FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
            rows.append({"file": f.name, "target": entry if isinstance(entry, str) else "", "guessed": guessed, "error": f"{type(e).__name__}: {str(e)[:200]}"})

    keys = ["file", "target", "guessed", "task", "metric", "best_by_cv", "cv", "holdout", "offered", "leak_warnings", "seconds", "error"]
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))  # noqa: E731
    L = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + ["| " + " | ".join(fmt(r.get(k)) for k in keys) + " |" for r in rows]
    (out / "batch_summary.md").write_text("\n".join(L) + "\n")
    (out / "batch_summary.json").write_text(json.dumps(rows, indent=2))
    print("\n" + "\n".join(L) + f"\n\nsaved: {out / 'batch_summary.md'}")


if __name__ == "__main__":
    main()
