"""Declarative experiment spec. Agents emit this, never code.

Why not generated Python: features must live inside the ONNX graph, so only transforms that
skl2onnx can convert are allowed (interactions, bins). Hyperparameters are clipped to hard bounds.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

NAME_RE = re.compile(r"^[a-z0-9_\-]{1,40}$")

# family -> {param: (type, lo, hi)}; applies to both classification and regression variants
BOUNDS: dict[str, dict[str, tuple[type, float, float]]] = {
    "lightgbm": {"n_estimators": (int, 50, 1000), "learning_rate": (float, 0.01, 0.3), "num_leaves": (int, 4, 128),
                 "max_depth": (int, -1, 12), "min_child_samples": (int, 5, 100), "subsample": (float, 0.5, 1.0),
                 "colsample_bytree": (float, 0.4, 1.0), "reg_lambda": (float, 0.0, 10.0)},
    "xgboost": {"n_estimators": (int, 50, 1000), "learning_rate": (float, 0.01, 0.3), "max_depth": (int, 2, 10),
                "subsample": (float, 0.5, 1.0), "colsample_bytree": (float, 0.4, 1.0),
                "min_child_weight": (float, 1, 10), "reg_lambda": (float, 0.0, 10.0)},
    "hist_gb": {"max_iter": (int, 50, 1000), "learning_rate": (float, 0.01, 0.3), "max_leaf_nodes": (int, 4, 64),
                "min_samples_leaf": (int, 5, 100), "l2_regularization": (float, 0.0, 10.0)},
    "random_forest": {"n_estimators": (int, 100, 500), "max_depth": (int, 3, 30), "min_samples_leaf": (int, 1, 20),
                      "max_features": (float, 0.3, 1.0)},
    "linear": {"C": (float, 0.001, 100.0), "alpha": (float, 0.001, 1000.0)},  # C: logreg, alpha: ridge
}
MAX_INTERACTIONS, MAX_BINS_COLS = 6, 4


class Experiment(BaseModel):
    name: str
    model: Literal["lightgbm", "xgboost", "hist_gb", "random_forest", "linear"]
    params: dict[str, float | int] = Field(default_factory=dict)
    interactions: list[list[str]] = Field(default_factory=list)  # pairs of numeric columns
    bin_columns: list[str] = Field(default_factory=list)  # numeric columns to one-hot bin
    n_bins: int = 5
    drop_columns: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = re.sub(r"[^a-z0-9_\-]", "_", v.lower())[:40]
        if not NAME_RE.match(v):
            raise ValueError("bad name")
        return v


def sanitize(exp: Experiment, features: list[str], numeric: list[str]) -> tuple[Experiment, list[str]]:
    """Clip params, drop unknown keys and unknown columns. Returns (clean spec, notes). Never trusts the LLM."""
    notes, bounds = [], BOUNDS[exp.model]
    params = {}
    for k, v in exp.params.items():
        if k not in bounds:
            notes.append(f"dropped unknown param {k}")
            continue
        typ, lo, hi = bounds[k]
        c = min(max(float(v), lo), hi)
        if c != float(v):
            notes.append(f"clipped {k} {v} -> {c}")
        params[k] = int(round(c)) if typ is int else float(c)
    feats, nums = set(features), set(numeric)
    drop = [c for c in dict.fromkeys(exp.drop_columns) if c in feats]
    keep_nums = nums - set(drop)
    pairs = [p for p in exp.interactions if len(p) == 2 and p[0] != p[1] and p[0] in keep_nums and p[1] in keep_nums][:MAX_INTERACTIONS]
    bins = [c for c in dict.fromkeys(exp.bin_columns) if c in keep_nums][:MAX_BINS_COLS]
    if len(drop) != len(exp.drop_columns) or len(pairs) != len(exp.interactions) or len(bins) != len(exp.bin_columns):
        notes.append("removed unknown or invalid columns / ops")
    if len(drop) >= len(features):
        drop, notes = [], notes + ["cannot drop all features; ignored drop_columns"]
    clean = Experiment(name=exp.name, model=exp.model, params=params, interactions=pairs, bin_columns=bins,
                       n_bins=min(max(exp.n_bins, 3), 10), drop_columns=drop)
    return clean, notes
