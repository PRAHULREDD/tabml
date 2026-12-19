"""ONNX export with preprocessing inside the graph, parity check, latency, size."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from lightgbm import LGBMClassifier, LGBMRegressor
from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes, calculate_linear_regressor_output_shapes
from xgboost import XGBClassifier, XGBRegressor

PARITY_ATOL = 1e-5
PARITY_RTOL = 1e-4  # float32 graph vs float64 sklearn: pure atol=1e-5 fails on large-valued regression targets
TARGET_OPSET = {"": 15, "ai.onnx.ml": 3}

for _cls, _conv, _shape in [
    (LGBMClassifier, convert_lightgbm, calculate_linear_classifier_output_shapes),
    (LGBMRegressor, convert_lightgbm, calculate_linear_regressor_output_shapes),
    (XGBClassifier, convert_xgboost, calculate_linear_classifier_output_shapes),
    (XGBRegressor, convert_xgboost, calculate_linear_regressor_output_shapes),
]:
    _opts = {"nocl": [True, False], "zipmap": [True, False, "columns"]} if "Classifier" in _cls.__name__ else None
    update_registered_converter(_cls, f"Tabml{_cls.__name__}", _shape, _conv, **({"options": _opts} if _opts else {}))


def onnx_inputs(X, num_cols: list[str], cat_cols: list[str]) -> dict:
    """pandas frame -> dict of (n,1) arrays, one per column, as the graph expects."""
    feed = {c: X[c].to_numpy(dtype=np.float32).reshape(-1, 1) for c in num_cols}
    feed.update({c: X[c].to_numpy(dtype=object).astype(str).reshape(-1, 1) for c in cat_cols})
    return feed


def _append_expm1(model):
    """Regressor trained on log1p(y): add Exp and Sub(1) after the output so the ONNX file predicts on the original scale."""
    import onnx
    from onnx import TensorProto, helper
    g = model.graph
    out = g.output[0]
    raw = out.name + "_log"
    for n in g.node:
        for i, o in enumerate(n.output):
            if o == out.name:
                n.output[i] = raw
    one = helper.make_tensor(out.name + "_one", TensorProto.FLOAT, [1], [1.0])
    g.initializer.append(one)
    g.node.extend([helper.make_node("Exp", [raw], [out.name + "_exp"]), helper.make_node("Sub", [out.name + "_exp", one.name], [out.name])])
    onnx.checker.check_model(model)
    return model


def convert(pipe, num_cols: list[str], cat_cols: list[str], task: str):
    from sklearn.compose import TransformedTargetRegressor
    if isinstance(pipe, TransformedTargetRegressor):
        return _append_expm1(convert(pipe.regressor_, num_cols, cat_cols, task))
    types = [(c, FloatTensorType([None, 1])) for c in num_cols] + [(c, StringTensorType([None, 1])) for c in cat_cols]
    opts = {id(pipe.steps[-1][1]): {"zipmap": False}} if task == "classification" else None
    return convert_sklearn(pipe, initial_types=types, options=opts, target_opset=TARGET_OPSET)


def _session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def export_one(pipe, X_parity, X_row, num_cols, cat_cols, task: str, path: Path) -> dict:
    """Convert, save, then verify. Never raises: failures are recorded, model is simply not offered."""
    out = {"onnx_exportable": False, "parity_passed": False, "onnx_file": None, "onnx_size_kb": None,
           "latency_ms_p50": None, "latency_ms_p95": None, "parity_max_abs_diff": None, "export_error": None}
    try:
        model = convert(pipe, num_cols, cat_cols, task)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(model.SerializeToString())
        out.update(onnx_exportable=True, onnx_file=path.name, onnx_size_kb=round(path.stat().st_size / 1024, 1))
        sess = _session(path)

        # parity: ONNX vs the fitted sklearn pipeline on the same rows
        res = sess.run(None, onnx_inputs(X_parity, num_cols, cat_cols))
        if task == "classification":
            ref = pipe.predict_proba(X_parity)
            got = np.asarray(res[1])
            label_ok = bool((np.asarray(res[0]).ravel() == pipe.predict(X_parity)).all())
        else:
            ref = pipe.predict(X_parity).reshape(-1, 1)
            got = np.asarray(res[0]).reshape(-1, 1)
            label_ok = True
        diff = np.abs(ref - got)
        out["parity_max_abs_diff"] = float(diff.max())
        out["parity_passed"] = bool((diff <= PARITY_ATOL + PARITY_RTOL * np.abs(ref)).all() and label_ok)

        # latency: single-row requests, CPU, 1 thread
        feed = onnx_inputs(X_row, num_cols, cat_cols)
        for _ in range(20):
            sess.run(None, feed)
        times = []
        for _ in range(300):
            t = time.perf_counter()
            sess.run(None, feed)
            times.append((time.perf_counter() - t) * 1000)
        out["latency_ms_p50"] = round(float(np.percentile(times, 50)), 4)
        out["latency_ms_p95"] = round(float(np.percentile(times, 95)), 4)
    except Exception as e:  # noqa: BLE001 - record and move on, leaderboard must still be produced
        out["export_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return out


def try_int8(src: Path, dst: Path) -> dict:
    """Dynamic INT8 quantization. Only MatMul/Gemm/Conv style ops are quantized; skl2onnx emits
    LinearClassifier/TreeEnsemble (ai.onnx.ml) for classic models, which are not. So this is usually a no-op,
    and we report that honestly instead of pretending."""
    import logging
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        logging.disable(logging.WARNING)
        quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
        a, b = src.stat().st_size, dst.stat().st_size
        if abs(a - b) < 64:
            dst.unlink(missing_ok=True)
            return {"int8": "not applicable (no quantizable ops: tree/linear ml-ops stay float)"}
        return {"int8": "ok", "int8_file": dst.name, "int8_size_kb": round(b / 1024, 1)}
    except Exception as e:  # noqa: BLE001
        dst.unlink(missing_ok=True)
        return {"int8": f"failed: {type(e).__name__}: {str(e)[:120]}"}
    finally:
        logging.disable(logging.NOTSET)
