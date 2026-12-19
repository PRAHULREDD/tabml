"""Load, profile, leakage-check, split. Polars for IO and profiling."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SEED = 42
ID_UNIQUE_RATIO = 0.95
LEAK_SCORE = 0.98  # single-feature CV score at or above this: column is dropped
LEAK_WARN = 0.90   # at or above this: column is kept but a warning is raised (review it by hand)


def load(path: str | Path) -> pl.DataFrame:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".csv":
        return pl.read_csv(p, infer_schema_length=10000)
    if ext == ".parquet":
        return pl.read_parquet(p)
    if ext in (".jsonl", ".ndjson"):
        return pl.read_ndjson(p)
    raise ValueError(f"Unsupported file type: {ext}. Use .csv, .parquet or .jsonl")


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_task(y: pl.Series) -> str:
    """classification if non-numeric, bool, or few distinct integer values."""
    if y.dtype in (pl.String, pl.Categorical, pl.Boolean):
        return "classification"
    if y.dtype.is_integer() and y.n_unique() <= max(20, int(0.05 * len(y))):
        return "classification"
    return "regression"


IMBALANCE_FRAC = 0.20   # binary target with a minority share below this: PR-AUC + class weights
SKEW_LOG = 1.0          # regression target skew above this (and all > 0): also try a log-target variant
HIGH_CARD = 30          # a categorical column keeps at most this many levels (rest = "other", all zeros)
RARE_MIN_COUNT = 5


def default_metric(task: str, n_classes: int, minority: float | None = None) -> str:
    if task == "regression":
        return "rmse"
    if n_classes == 2:
        return "pr_auc" if minority is not None and minority < IMBALANCE_FRAC else "roc_auc"
    return "f1_macro"


_DATE_RE = r"^\d{4}-\d{2}-\d{2}"


def find_date_columns(df: pl.DataFrame, target: str) -> dict:
    """Date/Datetime columns, and String columns that are ISO dates (YYYY-MM-DD[ T]hh:mm). Other formats are not guessed:
    day/month order is ambiguous (01/02/2020) and a wrong guess silently corrupts the feature."""
    out = {}
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        if s.dtype in (pl.Date, pl.Datetime):
            ts = s.cast(pl.Datetime)
        elif s.dtype == pl.String:
            nn = s.drop_nulls()
            if nn.len() == 0 or nn.head(2000).str.contains(_DATE_RE).mean() < 0.95:
                continue
            ts = s.str.to_datetime(strict=False)
            if ts.null_count() - s.null_count() > 0.05 * df.height:
                continue
        else:
            continue
        hr = ts.drop_nulls()
        out[c] = {"hour": bool(hr.len() and (hr.dt.hour().n_unique() > 1))}
    return out


def apply_dates(df: pl.DataFrame, info: dict) -> pl.DataFrame:
    """Replace each date column by numeric parts (year, month, day, weekday, [hour]). Same function at train and predict time."""
    for c, meta in info.items():
        if c not in df.columns:
            continue
        s = df[c]
        ts = s.cast(pl.Datetime) if s.dtype in (pl.Date, pl.Datetime) else s.cast(pl.String).str.to_datetime(strict=False)
        parts = {f"{c}_year": ts.dt.year(), f"{c}_month": ts.dt.month(), f"{c}_day": ts.dt.day(), f"{c}_weekday": ts.dt.weekday()}
        if meta.get("hour"):
            parts[f"{c}_hour"] = ts.dt.hour()
        df = df.drop(c).with_columns([v.cast(pl.Float64).alias(k) for k, v in parts.items()])
    return df


def auto_profile(df: pl.DataFrame, target: str, task: str, features: list[str]) -> dict:
    """What the data looks like and which settings that triggers. Shown to the user; nothing here is hidden."""
    a: dict = {"task": task}
    y = df[target]
    if task == "classification":
        counts = y.cast(pl.String).value_counts()["count"].to_numpy()
        a["n_classes"] = int(len(counts))
        a["minority_fraction"] = round(float(counts.min() / counts.sum()), 4)
        a["balanced_weights"] = bool(len(counts) == 2 and a["minority_fraction"] < IMBALANCE_FRAC) or bool(len(counts) > 2 and a["minority_fraction"] < IMBALANCE_FRAC / 2)
    else:
        v = y.cast(pl.Float64).drop_nulls().to_numpy()
        m, sd = float(v.mean()), float(v.std())
        a["target_skew"] = round(float(((v - m) ** 3).mean() / sd ** 3), 3) if sd > 0 else 0.0
        a["target_min"] = float(v.min())
        a["log_target_variants"] = bool(a["target_skew"] > SKEW_LOG and v.min() > 0)
    a["missing_columns"] = [c for c in features if df[c].null_count() > 0.05 * df.height]
    a["high_cardinality"] = [c for c in features if df[c].dtype in (pl.String, pl.Categorical) and df[c].n_unique() > HIGH_CARD]
    return a


def profile(df: pl.DataFrame, target: str) -> dict:
    cols = []
    n = df.height
    for name in df.columns:
        s = df[name]
        info = {
            "name": name,
            "dtype": str(s.dtype),
            "nulls": int(s.null_count()),
            "null_pct": round(s.null_count() / n * 100, 2) if n else 0.0,
            "n_unique": int(s.n_unique()),
        }
        if s.dtype.is_numeric():
            info.update(mean=_f(s.mean()), std=_f(s.std()), min=_f(s.min()), max=_f(s.max()))
        cols.append(info)
    return {"rows": n, "columns": df.width, "target": target, "column_info": cols}


def _f(x):
    return None if x is None else round(float(x), 6)


def _feature_kind(s: pl.Series) -> str:
    if s.dtype.is_numeric() and s.dtype != pl.Boolean:
        return "numeric"
    if s.dtype in (pl.String, pl.Categorical, pl.Boolean):
        return "categorical"
    return "unsupported"  # datetime, list, struct: dropped in phase 1


def _single_feature_score(x: np.ndarray, y: np.ndarray, task: str) -> float:
    """CV score of a depth-4 tree on one column. ~1.0 means the column nearly is the target."""
    x = x.reshape(-1, 1)
    if task == "classification":
        cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
        if len(np.unique(y)) == 2:
            p = cross_val_predict(DecisionTreeClassifier(max_depth=4, random_state=SEED), x, y, cv=cv, method="predict_proba")[:, 1]
            return float(roc_auc_score(y, p))
        pred = cross_val_predict(DecisionTreeClassifier(max_depth=4, random_state=SEED), x, y, cv=cv)
        return float((pred == y).mean())
    cv = KFold(3, shuffle=True, random_state=SEED)
    pred = cross_val_predict(DecisionTreeRegressor(max_depth=4, random_state=SEED), x, y, cv=cv)
    return float(r2_score(y, pred))


def detect_leakage(df: pl.DataFrame, target: str, task: str) -> dict:
    """Flag id-like columns and columns that predict the target almost perfectly alone."""
    n = df.height
    y_raw = df[target].to_numpy()
    y = y_raw if task == "regression" else np.unique(y_raw.astype(str), return_inverse=True)[1]
    id_like, suspicious, warn = [], [], []
    for name in df.columns:
        if name == target:
            continue
        s = df[name]
        kind = _feature_kind(s)
        if kind == "unsupported":
            continue
        if kind == "categorical" or s.dtype.is_integer():
            if s.n_unique() / n >= ID_UNIQUE_RATIO:
                id_like.append(name)
                continue
        filled = s.fill_null(0) if kind == "numeric" else s.cast(pl.String).fill_null("__missing__")
        x = filled.to_numpy() if kind == "numeric" else np.unique(filled.to_numpy(), return_inverse=True)[1]
        score = _single_feature_score(x.astype(float), y, task)
        if score >= LEAK_SCORE:
            suspicious.append({"column": name, "single_feature_score": round(score, 4)})
        elif score >= LEAK_WARN:
            warn.append({"column": name, "single_feature_score": round(score, 4)})
    return {"id_like": id_like, "suspicious": suspicious, "warn": warn, "threshold": LEAK_SCORE, "warn_threshold": LEAK_WARN}


def duplicates_across_split(dev: pl.DataFrame, hold: pl.DataFrame, features: list[str]) -> int:
    """Rows in holdout whose feature values also appear in dev. Inflates holdout score."""
    if not features or hold.height == 0:
        return 0
    return int(hold.select(features).join(dev.select(features).unique(), on=features, how="semi").height)


def split(df: pl.DataFrame, target: str, task: str, holdout_frac: float = 0.2):
    """Seeded dev/holdout split. Holdout is locked: only scored in the final step."""
    idx = np.arange(df.height)
    strat = df[target].cast(pl.String).to_numpy() if task == "classification" else None
    if strat is not None:
        _, counts = np.unique(strat, return_counts=True)
        if counts.min() < 2:
            strat = None
    dev_i, hold_i = train_test_split(idx, test_size=holdout_frac, random_state=SEED, stratify=strat)
    return df[np.sort(dev_i)], df[np.sort(hold_i)]


def prepare(path: str | Path, target: str, task: str | None = None, keep_flagged: bool = False, drop: list[str] | None = None):
    """Load, profile, drop unusable/flagged columns, split. Returns everything run() needs."""
    df = load(path)
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not in columns: {df.columns}")
    df = df.filter(pl.col(target).is_not_null())
    task = task or detect_task(df[target])
    prof = profile(df, target)

    dropped: dict[str, str] = {}
    for name in drop or []:
        if name == target:
            raise ValueError("Cannot drop the target column")
        if name not in df.columns:
            raise ValueError(f"--drop column '{name}' not in columns: {df.columns}")
        dropped[name] = "dropped by user"
    df = df.drop(list(dropped))
    date_info = find_date_columns(df, target)
    df = apply_dates(df, date_info)
    for name in df.columns:
        if name != target and _feature_kind(df[name]) == "unsupported":
            dropped[name] = "unsupported dtype (phase 1)"
        elif name != target and df[name].n_unique() <= 1:
            dropped[name] = "constant column"
    leak = detect_leakage(df.drop([c for c in dropped if c in df.columns]), target, task)
    if not keep_flagged:
        for name in leak["id_like"]:
            dropped[name] = "id-like (near-unique values)"
        for item in leak["suspicious"]:
            dropped[item["column"]] = f"possible leakage (single-feature score {item['single_feature_score']})"
    df = df.drop([c for c in dropped if c in df.columns])
    features = [c for c in df.columns if c != target]
    if not features:
        raise ValueError("No usable feature columns left after dropping flagged columns")

    dev, hold = split(df, target, task)
    prof["task"] = task
    prof["date_columns"] = date_info
    prof["auto"] = auto_profile(dev, target, task, features)
    prof["leakage"] = leak
    prof["dropped_columns"] = dropped
    prof["features"] = features
    prof["duplicate_rows_dev_in_holdout"] = duplicates_across_split(dev, hold, features)
    prof["n_dev"], prof["n_holdout"] = dev.height, hold.height
    return dev, hold, features, task, prof
