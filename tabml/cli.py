import argparse
import os

from . import models, pipeline
from .llm import make_llm


def _load_env():
    """Read .env (KEY=VALUE lines) into the environment without extra dependencies."""
    try:
        for line in open(".env"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass


def main(argv=None):
    _load_env()
    p = argparse.ArgumentParser(prog="tabml", description="Train baselines (+ optional agents) on a tabular file, export top-K ONNX models.")
    p.add_argument("file", help=".csv, .parquet or .jsonl")
    p.add_argument("--target", required=True, help="target column")
    p.add_argument("--task", choices=["classification", "regression"], help="auto-detected if omitted")
    p.add_argument("--metric", choices=models.METRICS, help="default: roc_auc (binary), f1_macro (multiclass), rmse (regression)")
    p.add_argument("--top-k", type=int, default=3, help="models to export, 1-5 (default 3)")
    p.add_argument("--out", default="runs", help="output folder (default runs)")
    p.add_argument("--drop", nargs="+", default=None, metavar="COL", help="columns to exclude (e.g. a suspected proxy of the target)")
    p.add_argument("--keep-flagged", action="store_true", help="do not drop id-like or leaky columns")
    p.add_argument("--llm", default="none", choices=["none", "heuristic"], help="none = baselines only; heuristic = offline agent stand-in")
    p.add_argument("--max-iterations", type=int, default=4, help="agent loop cap, 1-4")
    p.add_argument("--max-llm-calls", type=int, default=40)
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--time-budget", type=float, default=None, help="wall-clock seconds")
    p.add_argument("--sandbox", choices=["auto", "docker", "local"], default=None)
    p.add_argument("--quantize", action="store_true", help="try INT8 (usually not applicable to tree/linear ONNX)")
    a = p.parse_args(argv)

    llm = make_llm(a.llm, max_calls=a.max_llm_calls, max_cost_usd=a.max_cost_usd)
    res = pipeline.run(a.file, a.target, a.out, a.task, a.metric, a.top_k, a.keep_flagged, quantize=a.quantize, llm=llm,
                       max_iterations=a.max_iterations, time_budget_s=a.time_budget, sandbox_mode=a.sandbox, drop=a.drop)
    for w in res["leak_warnings"]:
        print(f"WARNING: column '{w['column']}' alone scores {w['single_feature_score']} on the target. Possible leak or proxy. Check how it was made; exclude with --drop {w['column']}")
    arrow = "higher" if res["higher_is_better"] else "lower"
    print(f"\ntask={res['task']}  metric={res['metric']} ({arrow} is better)  run={res['run_dir']}\n")
    print(f"{'#':>2} {'model':<24}{'src':<9}{'cv':>9}{'holdout':>9}{'p50 ms':>8}{'KB':>8}  status")
    f = lambda v, n=4: "-" if v is None else f"{v:.{n}f}"  # noqa: E731
    for r in res["leaderboard"]:
        status = ("OFFERED" + (" *pareto" if r["pareto_optimal"] else "")) if r["offered"] else (
            "parity FAILED" if r["parity_passed"] is False and r["onnx_exportable"] else
            (f"export failed: {r['export_error']}" if r["onnx_exported"] else r.get("error", "not exported")))
        print(f"{r['rank']:>2} {r['model_id']:<24}{r['source']:<9}{f(r['cv_score']):>9}{f(r['holdout_score']):>9}{f(r['latency_ms_p50'], 3):>8}{f(r['onnx_size_kb'], 1):>8}  {status}")
    print("\nrecommended:", res["recommended"], "\nbest by CV (unbiased pick):", res["best_by_cv"])
    if llm:
        print("LLM usage:", llm.usage())


if __name__ == "__main__":
    main()
