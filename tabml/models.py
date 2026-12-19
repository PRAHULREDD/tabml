"""Baseline candidates, preprocessing, scoring, cross-validation."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import KBinsDiscretizer, PolynomialFeatures
from xgboost import XGBClassifier, XGBRegressor

SEED = 42
LOWER_IS_BETTER = {"rmse", "mae"}
METRICS = ["roc_auc", "pr_auc", "f1_macro", "balanced_accuracy", "accuracy", "rmse", "mae", "r2"]
MISSING = "__missing__"


def score(metric: str, y, pred, proba=None) -> float:
    if metric == "roc_auc":
        if proba is None:
            raise ValueError("roc_auc needs probabilities")
        return float(roc_auc_score(y, proba[:, 1] if proba.shape[1] == 2 else proba, **({} if proba.shape[1] == 2 else {"multi_class": "ovr"})))
    if metric == "pr_auc":
        if proba is None or proba.shape[1] != 2:
            raise ValueError("pr_auc needs a binary target with probabilities")
        return float(average_precision_score(y, proba[:, 1]))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y, pred))
    if metric == "f1_macro":
        return float(f1_score(y, pred, average="macro"))
    if metric == "accuracy":
        return float(accuracy_score(y, pred))
    if metric == "rmse":
        return float(np.sqrt(mean_squared_error(y, pred)))
    if metric == "mae":
        return float(mean_absolute_error(y, pred))
    if metric == "r2":
        return float(r2_score(y, pred))
    raise ValueError(f"Unknown metric {metric}. Choose from {METRICS}")


def sign(metric: str) -> int:
    """+1 if higher is better, -1 if lower is better. score*sign is always 'higher is better'."""
    return -1 if metric in LOWER_IS_BETTER else 1


def to_frame(df_pl, features: list[str], num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Polars -> pandas with stable dtypes: numerics float, categoricals str."""
    pdf = df_pl.select(features).to_pandas()
    for c in num_cols:
        # round to float32: ONNX graphs read float32, so train on exactly what they will see.
        # Without this, tree splits flip on unseen rows (parity diff ~10 on lightgbm/hist_gb regressors).
        pdf[c] = pdf[c].astype("float32")  # real float32 dtype: derived features (products, bins) then match the ONNX graph
    for c in cat_cols:
        pdf[c] = pdf[c].astype(object).where(pdf[c].notna(), MISSING).astype(str)
    return pdf


def split_columns(df_pl, features: list[str]):
    import polars as pl
    num = [c for c in features if df_pl[c].dtype.is_numeric() and df_pl[c].dtype != pl.Boolean]
    cat = [c for c in features if c not in num]
    return num, cat


def cat_levels_from(X: pd.DataFrame, cat_cols: list[str], top: int = 30, min_count: int = 5) -> dict[str, list[str]]:
    """Levels kept per categorical column (dev data only). Others encode as all zeros, which is what ONNX does for unseen values."""
    out = {}
    for c in cat_cols:
        vc = X[c].value_counts()
        keep = vc[vc >= min_count].head(top).index.tolist() or vc.head(1).index.tolist()
        out[c] = sorted(keep)
    return out


def preprocessor(num_cols: list[str], cat_cols: list[str], scale: bool, cat_levels: dict | None = None) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    parts = []
    if num_cols:
        parts.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        cats = [cat_levels[c] for c in cat_cols] if cat_levels else "auto"
        parts.append(("cat", OneHotEncoder(categories=cats, handle_unknown="ignore", sparse_output=False), cat_cols))
    return ColumnTransformer(parts)


SVM_MAX_ROWS = 5000    # SVM training is O(n^2) or worse: skipped above this many rows
KNN_MAX_ROWS = 30000   # the ONNX file holds the whole training set: skipped above this many rows


LOG_VARIANTS = ("ridge", "gradient_boosting", "lightgbm")   # regression models that also get a log-target twin


def candidates(task: str, num_cols: list[str], cat_cols: list[str], n_rows: int = 0, balanced: bool = False, pos_weight: float = 1.0,
               cat_levels: dict | None = None, log_target: bool = False) -> dict[str, Pipeline]:
    """Fixed baselines. Default hyperparameters on purpose: this is the yardstick agents must beat.
    (estimator, needs_scaling). Slow families are skipped on big data, by n_rows.
    balanced: class weights on (imbalanced classification). log_target: add '<name>__log' twins (skewed positive regression target)."""
    cw = "balanced" if balanced else None
    if task == "classification":
        spec = {
            "logreg": (LogisticRegression(max_iter=1000, random_state=SEED, class_weight=cw), True),
            "naive_bayes": (GaussianNB(), True),
            "decision_tree": (DecisionTreeClassifier(max_depth=6, random_state=SEED, class_weight=cw), False),
            "random_forest": (RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1, class_weight=cw), False),
            "extra_trees": (ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=1, class_weight=cw), False),
            "gradient_boosting": (GradientBoostingClassifier(random_state=SEED), False),
            "hist_gb": (HistGradientBoostingClassifier(random_state=SEED, class_weight=cw), False),
            "lightgbm": (LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, class_weight=cw), False),
            "xgboost": (XGBClassifier(random_state=SEED, n_jobs=1, verbosity=0, **({"scale_pos_weight": pos_weight} if balanced and pos_weight != 1.0 else {})), False),
        }
        if n_rows <= KNN_MAX_ROWS:
            spec["knn"] = (KNeighborsClassifier(n_neighbors=15), True)
        if n_rows <= SVM_MAX_ROWS:
            spec["svm"] = (SVC(probability=True, random_state=SEED, class_weight=cw), True)
    else:
        spec = {
            "linear": (LinearRegression(), True),
            "ridge": (Ridge(random_state=SEED), True),
            "decision_tree": (DecisionTreeRegressor(max_depth=6, random_state=SEED), False),
            "random_forest": (RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1), False),
            "extra_trees": (ExtraTreesRegressor(n_estimators=200, random_state=SEED, n_jobs=1), False),
            "gradient_boosting": (GradientBoostingRegressor(random_state=SEED), False),
            "hist_gb": (HistGradientBoostingRegressor(random_state=SEED), False),
            "lightgbm": (LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1), False),
            "xgboost": (XGBRegressor(random_state=SEED, n_jobs=1, verbosity=0), False),
        }
        if n_rows <= KNN_MAX_ROWS:
            spec["knn"] = (KNeighborsRegressor(n_neighbors=15), True)
        if n_rows <= SVM_MAX_ROWS:
            spec["svm"] = (SVR(), True)
    out = {name: Pipeline([("prep", preprocessor(num_cols, cat_cols, scale, cat_levels)), ("model", est)]) for name, (est, scale) in spec.items()}
    if task == "regression" and log_target:
        for name in LOG_VARIANTS:
            out[f"{name}__log"] = TransformedTargetRegressor(regressor=clone(out[name]), func=np.log1p, inverse_func=np.expm1)
    return out


def predict(pipe: Pipeline, X, task: str):
    if task == "classification":
        proba = pipe.predict_proba(X)
        return proba.argmax(axis=1), proba
    return pipe.predict(X), None


def cross_validate(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, task: str, metric: str, folds: int = 5):
    """Mean/std CV score on the dev set. These folds are the 'validation' the critic will use later."""
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED) if task == "classification" else KFold(folds, shuffle=True, random_state=SEED)
    scores = []
    for tr, va in cv.split(X, y if task == "classification" else None):
        m = clone(pipe).fit(X.iloc[tr], y[tr])
        pred, proba = predict(m, X.iloc[va], task)
        scores.append(score(metric, y[va], pred, proba))
    return float(np.mean(scores)), float(np.std(scores))


def fit_timed(pipe: Pipeline, X, y):
    t = time.perf_counter()
    m = clone(pipe).fit(X, y)
    return m, time.perf_counter() - t


def build_pipeline(exp, task: str, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    """Experiment spec -> sklearn pipeline. Every op here has an skl2onnx converter."""
    drop = set(exp.drop_columns)
    nums = [c for c in num_cols if c not in drop]
    cats = [c for c in cat_cols if c not in drop]
    scale = exp.model == "linear"
    parts = []
    if nums:
        steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
        parts.append(("num", Pipeline(steps), nums))
    if cats:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    for i, (a, b) in enumerate(exp.interactions):
        parts.append((f"ix{i}", Pipeline([("imp", SimpleImputer(strategy="median")),
                                         ("poly", PolynomialFeatures(2, interaction_only=True, include_bias=False))]), [a, b]))
    if exp.bin_columns:
        parts.append(("bins", Pipeline([("imp", SimpleImputer(strategy="median")),
                                        ("kb", KBinsDiscretizer(n_bins=exp.n_bins, encode="onehot-dense", strategy="quantile"))]), exp.bin_columns))
    p, clf = exp.params, task == "classification"
    if exp.model == "lightgbm":
        est = (LGBMClassifier if clf else LGBMRegressor)(random_state=SEED, n_jobs=1, verbose=-1, **p)
    elif exp.model == "xgboost":
        est = (XGBClassifier if clf else XGBRegressor)(random_state=SEED, n_jobs=1, verbosity=0, **p)
    elif exp.model == "hist_gb":
        est = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(random_state=SEED, **p)
    elif exp.model == "random_forest":
        est = (RandomForestClassifier if clf else RandomForestRegressor)(random_state=SEED, n_jobs=1, **p)
    else:
        est = LogisticRegression(max_iter=1000, random_state=SEED, **({"C": p["C"]} if "C" in p else {})) if clf else Ridge(random_state=SEED, **({"alpha": p["alpha"]} if "alpha" in p else {}))
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", est)])
