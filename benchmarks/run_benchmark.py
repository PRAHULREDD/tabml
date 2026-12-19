"""Honest benchmark: same dev/holdout split for every method, holdout scored once.

  python benchmarks/run_benchmark.py                                  # offline datasets, baselines only
  python benchmarks/run_benchmark.py --llm heuristic                  # + offline agent stand-in
  python benchmarks/run_benchmark.py --llm none --openml credit-g,blood-transfusion-service-center,diabetes
Columns:
  lightgbm      default LightGBM (also a tabml baseline)
  flaml         FLAML AutoML on dev, fixed time budget
  tabml_cv      holdout score of the baseline chosen by CV (unbiased pick; NOT the best-holdout row, that is optimistic)
  tabml_agents  holdout score of the model chosen by CV among baselines + accepted agent models (needs --llm)
Losses are published too.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn import datasets  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402

from tabml import data, models, pipeline  # noqa: E402
from tabml.llm import make_llm  # noqa: E402

FLAML_METRIC = {"roc_auc": "roc_auc", "f1_macro": "macro_f1", "accuracy": "accuracy", "rmse": "rmse", "mae": "mae", "r2": "r2"}


def builtin(name):
    f = {"breast_cancer": datasets.load_breast_cancer, "wine": datasets.load_wine, "diabetes": datasets.load_diabetes}[name]
    return f(as_frame=True).frame, "target"


def openml(name):
    b = datasets.fetch_openml(name, as_frame=True, parser="auto")
    df = b.frame.copy()
    return df, b.target.name


def flaml_holdout(path, target, seconds):
    from flaml import AutoML
    dev, hold, features, task, _ = data.prepare(path, target)
    num, cat = models.split_columns(dev, features)
    Xd, Xh = (models.to_frame(d, features, num, cat) for d in (dev, hold))
    for c in cat:
        allv = sorted(set(Xd[c]) | set(Xh[c]))
        Xd[c], Xh[c] = (x[c].astype(__import__("pandas").CategoricalDtype(allv)) for x in (Xd, Xh))
    if task == "classification":
        enc = LabelEncoder().fit(dev[target].cast(pl.String).to_numpy())
        yd, yh = (enc.transform(d[target].cast(pl.String).to_numpy()) for d in (dev, hold))
        metric = data.default_metric(task, len(enc.classes_))
    else:
        yd, yh = dev[target].to_numpy().astype(float), hold[target].to_numpy().astype(float)
        metric = "rmse"
    a = AutoML()
    t = time.time()
    a.fit(Xd, yd, task=task, metric=FLAML_METRIC[metric], time_budget=seconds, seed=42, verbose=0, estimator_list=["lgbm", "xgboost", "rf", "extra_tree"])
    if task == "classification":
        proba = a.predict_proba(Xh)
        return models.score(metric, yh, proba.argmax(1), proba), time.time() - t
    return models.score(metric, yh, a.predict(Xh)), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builtin", default="breast_cancer,wine,diabetes")
    ap.add_argument("--openml", default="", help="comma-separated OpenML dataset names (needs internet)")
    ap.add_argument("--llm", default="none", choices=["none", "heuristic"])
    ap.add_argument("--flaml-seconds", type=int, default=60)
    ap.add_argument("--out", default="benchmarks/results")
    ap.add_argument("--sandbox", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)

    jobs = [(n, *builtin(n)) for n in a.builtin.split(",") if n] + [(n, *openml(n)) for n in a.openml.split(",") if n]
    rows = []
    for name, df, target in jobs:
        path = out / "data" / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"== {name}", flush=True)
        t = time.time()
        base = pipeline.run(str(path), target, str(out / "runs"), top_k=1)
        t_base = time.time() - t
        sgn = 1 if base["higher_is_better"] else -1
        pick = lambda lb: max((r for r in lb if r["cv_score"] is not None), key=lambda r: r["cv_score"] * sgn)  # noqa: E731
        row = {"dataset": name, "task": base["task"], "metric": base["metric"], "higher_is_better": base["higher_is_better"],
               "lightgbm": next(r["holdout_score"] for r in base["leaderboard"] if r["model_id"] == "lightgbm"),
               "tabml_cv": pick(base["leaderboard"])["holdout_score"], "tabml_cv_model": pick(base["leaderboard"])["model_id"], "tabml_seconds": round(t_base, 1)}
        try:
            row["flaml"], row["flaml_seconds"] = flaml_holdout(str(path), target, a.flaml_seconds)
        except Exception as e:  # noqa: BLE001
            row["flaml"], row["flaml_error"] = None, str(e)[:120]
        if a.llm != "none":
            llm = make_llm(a.llm)
            t = time.time()
            ag = pipeline.run(str(path), target, str(out / "runs"), top_k=1, llm=llm, sandbox_mode=a.sandbox)
            p = pick(ag["leaderboard"])
            row.update(tabml_agents=p["holdout_score"], tabml_agents_model=p["model_id"], agent_seconds=round(time.time() - t, 1), llm_usage=llm.usage())
        rows.append(row)
        print(json.dumps(row), flush=True)

    (out / "results.json").write_text(json.dumps(rows, indent=2))
    fmt = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
    L = ["| dataset | metric | lightgbm | flaml | tabml_cv | tabml_agents | winner |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        s = 1 if r["higher_is_better"] else -1
        cand = {k: r[k] for k in ("lightgbm", "flaml", "tabml_cv", "tabml_agents") if r.get(k) is not None}
        best = max(c * s for c in cand.values())
        wins = [k for k, c in cand.items() if abs(c * s - best) < 1e-9]
        win = wins[0] if len(wins) == 1 else "tie: " + "/".join(wins)
        L.append(f"| {r['dataset']} | {r['metric']} ({'higher' if s == 1 else 'lower'} better) | " + " | ".join(fmt(r.get(k)) for k in ("lightgbm", "flaml", "tabml_cv", "tabml_agents")) + f" | {win} |")
    (out / "results.md").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
