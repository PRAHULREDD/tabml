"""Reporting-only diagnostics for one model: importance, confusion matrix, ROC/PR curves, best threshold, residuals.
Nothing here is used to pick a model. Importance and curves use the holdout; the threshold is chosen on dev out-of-fold predictions only.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold

from . import models

MAX_POINTS = 120


def _thin(a: np.ndarray, k: int = MAX_POINTS) -> list[float]:
    if len(a) > k:
        a = a[np.linspace(0, len(a) - 1, k).astype(int)]
    return [round(float(x), 4) for x in a]


def importance(pipe, X, y, task: str, metric: str, repeats: int = 5) -> list[dict]:
    sgn = models.sign(metric)

    def scorer(est, Xv, yv):
        pred, proba = models.predict(est, Xv, task)
        return models.score(metric, yv, pred, proba) * sgn

    r = permutation_importance(pipe, X, y, scoring=scorer, n_repeats=repeats, random_state=models.SEED, n_jobs=1)
    order = np.argsort(-r.importances_mean)
    return [{"feature": X.columns[i], "drop": round(float(r.importances_mean[i]), 5), "std": round(float(r.importances_std[i]), 5)} for i in order]


def best_threshold(pipe, X_dev, y_dev, folds: int = 5) -> float:
    """Binary only. Threshold with the best F1 on dev out-of-fold probabilities."""
    oof = np.zeros(len(y_dev))
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=models.SEED).split(X_dev, y_dev):
        oof[va] = clone(pipe).fit(X_dev.iloc[tr], y_dev[tr]).predict_proba(X_dev.iloc[va])[:, 1]
    ts = np.unique(np.quantile(oof, np.linspace(0.02, 0.98, 97)))
    f1s = [f1_score(y_dev, oof >= t) for t in ts]
    return float(ts[int(np.argmax(f1s))])


def build(model_id: str, pipe, X_dev, y_dev, X_hold, y_hold, task: str, metric: str, classes: list | None) -> dict:
    out: dict = {"model": model_id, "metric": metric, "on": "holdout", "importance": importance(pipe, X_hold, y_hold, task, metric)[:15]}
    if task == "classification":
        pred, proba = models.predict(pipe, X_hold, task)
        out["classes"] = classes
        out["confusion"] = confusion_matrix(y_hold, pred, labels=list(range(len(classes)))).tolist()
        if len(classes) == 2:
            fpr, tpr, _ = roc_curve(y_hold, proba[:, 1])
            pr, rc, _ = precision_recall_curve(y_hold, proba[:, 1])
            out["roc"] = {"fpr": _thin(fpr), "tpr": _thin(tpr)}
            out["pr"] = {"recall": _thin(rc[::-1]), "precision": _thin(pr[::-1]), "base_rate": round(float(np.mean(y_hold)), 4)}
            t = best_threshold(pipe, X_dev, y_dev)
            out["threshold"] = {"value": round(t, 4), "f1_at_0.5": round(float(f1_score(y_hold, proba[:, 1] >= 0.5)), 4),
                                "f1_at_value": round(float(f1_score(y_hold, proba[:, 1] >= t)), 4),
                                "note": "chosen on dev out-of-fold predictions; apply it to the ONNX probabilities yourself"}
    else:
        pred = pipe.predict(X_hold)
        res = y_hold - pred
        k = min(len(y_hold), 300)
        idx = np.random.default_rng(models.SEED).choice(len(y_hold), k, replace=False)
        out["residuals"] = {"pred": [round(float(v), 4) for v in pred[idx]], "actual": [round(float(v), 4) for v in y_hold[idx]],
                            "mae": round(float(np.abs(res).mean()), 4), "bias": round(float(res.mean()), 4)}
    return out
