"""Runs inside the sandbox: python -m tabml.worker <in_dir> <out_dir>.

Reads meta.json, dev.parquet, spec.json. Cross-validates on dev only (holdout is never mounted),
fits on all of dev, writes metrics.json + pipeline.joblib to out_dir.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import models
from .spec import Experiment


def main(in_dir: str, out_dir: str) -> None:
    i, o = Path(in_dir), Path(out_dir)
    meta = json.loads((i / "meta.json").read_text())
    exp = Experiment.model_validate_json((i / "spec.json").read_text())  # re-validated inside the sandbox
    df = pd.read_parquet(i / "dev.parquet")
    num, cat, task, metric = meta["num_cols"], meta["cat_cols"], meta["task"], meta["metric"]
    X, y = df[num + cat], df["__y__"].to_numpy()
    pipe = models.build_pipeline(exp, task, num, cat)
    t = time.perf_counter()
    cv_mean, cv_std = models.cross_validate(pipe, X, y, task, metric, meta["folds"])
    fit, secs = models.fit_timed(pipe, X, y)
    pred, proba = models.predict(fit, X, task)
    train_score = models.score(metric, y, pred, proba)
    joblib.dump(fit, o / "pipeline.joblib")
    (o / "metrics.json").write_text(json.dumps({"cv_mean": cv_mean, "cv_std": cv_std, "train_score": float(train_score),
                                                "fit_seconds": secs, "total_seconds": time.perf_counter() - t}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
