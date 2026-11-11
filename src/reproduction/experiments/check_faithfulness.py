"""Prove that the adapter reproduces the authors' native pipeline exactly.

    python -m reproduction.experiments.check_faithfulness --model qwen3-0.6b --dataset covid \
        [--variant fixed-1.5] [--limit 10]

Steps:

1. Write our candidate pool in the JSONL format their BEIR loader reads
   (``data/beir-eval-bm25-top100/<name>.jsonl`` inside the submodule, a git-ignored path).
2. Run their ``main.py`` untouched on it, with the arguments their scripts pass.
3. Run our adapter (``run_upstream``) on the same queries.
4. Compare, query by query, the rankings their log prints (``提取结果: base, capcal``) with
   the rankings the adapter captured, and their ``bias_results.csv`` with ours.

Any difference means the adapter changed something and must be fixed before it is used.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from reproduction import paths
from reproduction.config import load_experiment, load_model
from reproduction.data.loaders import load_instances
from reproduction.data.registry import get_dataset
from reproduction.experiments import run_upstream
from reproduction.experiments.upstream import UPSTREAM_CODE_DIR, write_upstream_beir_file
from reproduction.utils import get_logger, write_json

log = get_logger(__name__)

UPSTREAM_DATA_ROOT = paths.UPSTREAM_ROOT / "data"  # git-ignored inside the submodule
_RESULT_LINE = re.compile(r"提取结果:\s*(\[[^\]]*\]),\s*(\[[^\]]*\]),")


def _ensure_beir_dataset(name: str) -> Path:
    """Their loader also wants the BEIR queries/qrels files; fetch them with their script."""
    beir_name = {"covid": "trec-covid"}.get(name, name)
    target = UPSTREAM_DATA_ROOT / "beir" / beir_name
    if (target / "queries.jsonl").exists():
        return target
    log.info("downloading BEIR %s with the upstream script into %s", beir_name, target.parent)
    subprocess.run(
        [
            sys.executable,
            str(UPSTREAM_CODE_DIR / "dataloader" / "download_datasets.py"),
            "--datasets",
            beir_name,
        ],
        check=True,
        env={**os.environ, "RERANK_BIAS_DATA_ROOT": str(UPSTREAM_DATA_ROOT)},
    )
    return target


def _run_native(
    *, model_cfg, exp_cfg, variant: dict, dataset: str, n_queries: int, out_dir: Path
) -> Path:
    """Their main.py, their arguments (as run_qwen_suite.sh builds them), our data root."""
    rr = exp_cfg["reranking"]
    beir_name = {"covid": "trec-covid"}.get(dataset, dataset)
    cmd = [
        sys.executable,
        str(UPSTREAM_CODE_DIR / "main" / "main.py"),
        "--dataset_type",
        "beir",
        "--dataset_name",
        beir_name,
        "--experiment_type",
        variant["experiment_type"],
        "--output_dir",
        str(out_dir),
        "--num_queries",
        str(n_queries),
        "--passages_per_query",
        str(rr["depth"]),
        "--bias_rate",
        str(variant["bias_rate"]),
        "--seed",
        str(rr["seed"]),
        "--model_name",
        model_cfg["repo_id"],
        "--device",
        "auto",
        "--max_length",
        str(rr["max_length"]),
        "--cache_use",
        "--verbose",
        "--use_bm25_retrieval",
        "--bm25_top_k",
        "100",
    ]
    env = {
        **os.environ,
        "RERANK_BIAS_DATA_ROOT": str(UPSTREAM_DATA_ROOT),
        "RERANK_BIAS_HF_HOME": str(paths.hf_home()),
        "HF_HUB_OFFLINE": "1",
    }
    log_dir = paths.UPSTREAM_ROOT / "log"
    before = set(log_dir.glob("*.log")) if log_dir.exists() else set()
    log.info("native run: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(paths.UPSTREAM_ROOT), env=env)
    new_logs = sorted(set(log_dir.glob("*.log")) - before, key=lambda p: p.stat().st_mtime)
    if not new_logs:
        raise RuntimeError("native run produced no log file; cannot extract rankings")
    return new_logs[-1]


def _rankings_from_native_log(log_path: Path) -> list[tuple[list[int], list[int]]]:
    found = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m = _RESULT_LINE.search(line)
        if m:
            found.append((ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))))
    return found


def _csv_rows(path: Path) -> dict[str, dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return {row["query_id"]: row for row in csv.DictReader(fh)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--experiment", default="table1")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--dataset", default="covid")
    parser.add_argument("--variant", default="fixed-1.5")
    parser.add_argument("--limit", type=int, default=None, help="first N queries only")
    args = parser.parse_args(argv)

    spec = get_dataset(args.dataset)
    if spec.group != "beir":
        raise SystemExit("the native path is only reconstructible for BEIR datasets")
    exp_cfg = load_experiment(args.experiment)
    model_cfg = load_model(args.model)
    variant = exp_cfg["variants"][args.variant]
    rr = exp_cfg["reranking"]

    instances = load_instances(spec.name, depth=int(rr["pool_depth"]))
    if args.limit:
        instances = instances[: args.limit]
    n = len(instances)

    # 1. our pool in their format, at the path their loader auto-discovers
    beir_name = {"covid": "trec_covid"}.get(spec.name, spec.name.replace("-", "_"))
    their_file = UPSTREAM_DATA_ROOT / "beir-eval-bm25-top100" / f"{beir_name}.jsonl"
    write_upstream_beir_file(instances, their_file)
    _ensure_beir_dataset(spec.name)
    # their loader caches processed data next to the dataset; stale caches would hide changes
    for stale in (UPSTREAM_DATA_ROOT / "beir" / "cache").glob("*.pkl"):
        stale.unlink()

    # 2. their pipeline, untouched
    out_root = paths.results_root() / "raw" / "faithfulness" / args.model / spec.name / args.variant
    native_dir = out_root / "native"
    native_dir.mkdir(parents=True, exist_ok=True)
    native_log = _run_native(
        model_cfg=model_cfg,
        exp_cfg=exp_cfg,
        variant=variant,
        dataset=spec.name,
        n_queries=n,
        out_dir=native_dir,
    )
    native_rankings = _rankings_from_native_log(native_log)

    # 3. the adapter on the same queries (first N, in file order)
    adapter_argv = [
        "--experiment",
        args.experiment,
        "--model",
        args.model,
        "--dataset",
        spec.name,
        "--variants",
        args.variant,
        "--force",
    ]
    if args.limit:
        adapter_argv += ["--limit", str(args.limit)]
    run_upstream.main(adapter_argv)
    exp_name = exp_cfg["name"] + (f"-limit{args.limit}" if args.limit else "")
    adapter_dir = run_upstream.run_dir_for(
        exp_name, args.model, spec.name, args.variant, int(rr["seed"])
    )
    adapter_rows = [
        json.loads(line) for line in (adapter_dir / "rankings.jsonl").read_text().splitlines()
    ]

    # 4. compare
    report = {"n_queries": n, "native_log": str(native_log), "adapter_dir": str(adapter_dir)}
    mismatches = []
    if len(native_rankings) != len(adapter_rows):
        mismatches.append(f"count: native {len(native_rankings)} vs adapter {len(adapter_rows)}")
    for (nb, nc), row in zip(native_rankings, adapter_rows, strict=False):
        if nb != row["base_identifiers"] or nc != row["capcal_identifiers"]:
            mismatches.append(
                f"query {row['query_id']}: native {nb} / {nc} vs adapter {row['base_identifiers']} / {row['capcal_identifiers']}"
            )
    native_csv = _csv_rows(native_dir / "bias_results.csv")
    adapter_csv = _csv_rows(adapter_dir / "upstream" / "bias_results.csv")
    for qid, row in adapter_csv.items():
        other = native_csv.get(qid)
        if other is None:
            mismatches.append(f"query {qid}: missing from native CSV")
            continue
        for col, val in row.items():
            if col.startswith("nDCG@") and abs(float(val) - float(other[col])) > 1e-9:
                mismatches.append(f"query {qid} {col}: native {other[col]} vs adapter {val}")
    report["mismatches"] = mismatches
    report["faithful"] = not mismatches
    write_json(out_root / "report.json", report)
    if mismatches:
        log.error(
            "adapter is NOT faithful: %d mismatches (first: %s)", len(mismatches), mismatches[0]
        )
        return 1
    log.info("adapter is faithful: %d queries, identical rankings and per-query metrics", n)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
