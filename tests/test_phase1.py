"""One end-to-end test: a quiet break here means wrong or leaky models get offered."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tabml import pipeline


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"row_id": [f"id{i}" for i in range(n)], "age": rng.integers(18, 80, n).astype(float),
                       "city": rng.choice(["a", "b", "c", None], n), "income": rng.normal(50, 10, n)})
    df.loc[rng.choice(n, 40), "income"] = np.nan
    y = ((df.age > 45) ^ (df.city == "b")).astype(int)
    df["churned"] = y
    df["churn_copy"] = y  # leaky twin
    f = tmp_path / "d.csv"
    df.to_csv(f, index=False)

    res = pipeline.run(str(f), "churned", str(tmp_path / "runs"), top_k=3)
    prof = json.load(open(f"{res['run_dir']}/profile.json"))
    assert "row_id" in prof["dropped_columns"] and "churn_copy" in prof["dropped_columns"]

    offered = [r for r in res["leaderboard"] if r["offered"]]
    assert offered, "at least one model must be offered"
    for r in offered:  # every offered model has a file and passed parity
        assert r["parity_passed"] and (Path(res["run_dir"]) / "models" / r["onnx_file"]).exists()
    assert all(r["onnx_file"] is None for r in res["leaderboard"] if r["parity_passed"] is False)
    assert res["recommended"]["accuracy"] in {r["model_id"] for r in offered}
