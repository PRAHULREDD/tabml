"""Measure an ONNX model on this device. Needs only: pip install onnxruntime numpy

  python latency.py model.onnx --runs 500 --threads 1
Copy the .onnx file to the Raspberry Pi (or any device) and run this there.
Inputs are random: numeric inputs ~ N(0,1), string inputs = "a" (unknown category). Timing only, not accuracy.
"""
import argparse
import platform
import time

import numpy as np
import onnxruntime as ort

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--runs", type=int, default=500)
p.add_argument("--threads", type=int, default=1)
a = p.parse_args()

so = ort.SessionOptions()
so.intra_op_num_threads = a.threads
s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
feed = {}
for i in s.get_inputs():
    feed[i.name] = np.array([["a"]], dtype=object) if "string" in i.type else np.random.randn(1, 1).astype(np.float32)
for _ in range(30):
    s.run(None, feed)
ts = []
for _ in range(a.runs):
    t = time.perf_counter()
    s.run(None, feed)
    ts.append((time.perf_counter() - t) * 1000)
print(f"device={platform.machine()} {platform.system()}  onnxruntime={ort.__version__}  threads={a.threads}  inputs={len(feed)}")
print(f"p50={np.percentile(ts, 50):.4f} ms  p95={np.percentile(ts, 95):.4f} ms  mean={np.mean(ts):.4f} ms  runs={a.runs}")
