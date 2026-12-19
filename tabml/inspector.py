"""Look at an uploaded file before training: columns, a guessed target, and per-column leak scores.
No LLM involved. Everything here is plain Polars/sklearn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from . import data

TARGET_NAMES = ("target", "label", "class", "y", "outcome")
LEAK_SAMPLE = 20000


def guess_target(cols: list[str]) -> str:
    low = {c.lower(): c for c in cols}
    return next((low[n] for n in TARGET_NAMES if n in low), cols[-1])


def _sample(s: pl.Series, k: int = 3) -> list[str]:
    vals = s.drop_nulls().head(k).to_list()
    return [str(v)[:40] for v in vals]


def inspect(path: str | Path) -> dict:
    df = data.load(path)
    n = df.height
    cols = []
    for name in df.columns:
        s = df[name]
        nu = s.n_unique()
        cols.append({"name": name, "dtype": str(s.dtype), "kind": data._feature_kind(s), "nulls": int(s.null_count()),
                     "null_pct": round(100 * s.null_count() / max(n, 1), 1), "n_unique": int(nu),
                     "unique_ratio": round(nu / max(n, 1), 3), "samples": _sample(s)})
    return {"rows": n, "columns": cols, "guessed_target": guess_target(df.columns)}


def leak_scores(path: str | Path, target: str, task: str | None = None) -> dict:
    """Per-column single-feature score against the target (same method as the training-time check)."""
    df = data.load(path)
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not in columns")
    df = df.filter(pl.col(target).is_not_null())
    if df.height > LEAK_SAMPLE:
        df = df.sample(LEAK_SAMPLE, seed=data.SEED)
    task = task or data.detect_task(df[target])
    y_raw = df[target].to_numpy()
    y = y_raw if task == "regression" else np.unique(y_raw.astype(str), return_inverse=True)[1]
    n, out = df.height, {}
    dates = data.find_date_columns(df, target)
    for name in df.columns:
        if name == target:
            continue
        if name in dates:
            out[name] = {"score": None, "status": "date"}   # becomes year/month/day/weekday columns at training
            continue
        s = df[name]
        kind = data._feature_kind(s)
        if kind == "unsupported":
            out[name] = {"score": None, "status": "unsupported"}
            continue
        if (kind == "categorical" or s.dtype.is_integer()) and s.n_unique() / n >= data.ID_UNIQUE_RATIO:
            out[name] = {"score": None, "status": "id-like"}
            continue
        filled = s.fill_null(0) if kind == "numeric" else s.cast(pl.String).fill_null("__missing__")
        x = filled.to_numpy() if kind == "numeric" else np.unique(filled.to_numpy(), return_inverse=True)[1]
        try:
            sc = data._single_feature_score(x.astype(float), y, task)
        except Exception:  # noqa: BLE001  (one bad column must not break the page)
            out[name] = {"score": None, "status": "unsupported"}
            continue
        st = "drop" if sc >= data.LEAK_SCORE else "warn" if sc >= data.LEAK_WARN else "ok"
        out[name] = {"score": round(sc, 4), "status": st}
    feats = [c for c in df.columns if c != target]
    auto = data.auto_profile(data.apply_dates(df, dates), target, task, [c for c in data.apply_dates(df, dates).columns if c != target])
    auto["metric"] = data.default_metric(task, auto.get("n_classes", 0), auto.get("minority_fraction"))
    auto["date_columns"] = list(dates)
    return {"target": target, "task": task, "sampled_rows": n, "auto": auto, "scores": out,
            "warn_threshold": data.LEAK_WARN, "drop_threshold": data.LEAK_SCORE}
