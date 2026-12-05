#!/usr/bin/env python
"""Submit the Table 1 reproduction as one SLURM job per (model, dataset, variant).

    python scripts/slurm/submit_table1.py --models qwen3-0.6b --dry-run
    python scripts/slurm/submit_table1.py --models qwen3-0.6b --datasets dl19 covid
    python scripts/slurm/submit_table1.py --models all --seconds-per-query 12

Resources come from configs/models/<key>.yaml. The wall time is estimated from the number
of queries, the number of variants and --seconds-per-query (measured in the smoke test),
with a safety factor, and capped at the partition limit. Jobs whose variants all have a
metrics.json already are skipped unless --force.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from reproduction import paths  # noqa: E402
from reproduction.config import load_experiment, load_model  # noqa: E402
from reproduction.data.loaders import load_qrels  # noqa: E402

SBATCH_SCRIPT = REPO_ROOT / "scripts" / "slurm" / "run_upstream.sbatch"
MAX_HOURS = 120  # Snellius GPU partitions: 5 days


def _n_queries(dataset: str, cap: int | None) -> int:
    n = len(load_qrels(dataset))
    return min(n, cap) if cap else n


def _walltime(n_queries: int, n_variants: int, sec_per_query: float, safety: float) -> str:
    seconds = n_queries * n_variants * sec_per_query * safety + 15 * 60  # + model load / startup
    hours = min(MAX_HOURS, max(1, math.ceil(seconds / 3600)))
    return f"{hours:02d}:00:00"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--experiment", default="table1")
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--num-queries", type=int, default=None, help="pass through to run_upstream"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="smoke test: first N queries, written to runs/<experiment>-limitN",
    )
    parser.add_argument(
        "--seconds-per-query",
        type=float,
        default=30.0,
        help="per variant, for the wall-time estimate",
    )
    parser.add_argument(
        "--safety", type=float, default=2.0, help="multiplier on the estimated time"
    )
    parser.add_argument(
        "--partition", default=None, help="override the partition from the model config"
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the sbatch commands only")
    args = parser.parse_args(argv)

    exp = load_experiment(args.experiment)
    models = exp["models"] if args.models == ["all"] else args.models
    datasets = exp["datasets"] if args.datasets == ["all"] else args.datasets
    variants = args.variants or list(exp["variants"])
    seed = args.seed if args.seed is not None else int(exp["reranking"]["seed"])

    submitted = 0
    for model_key in models:
        mcfg = load_model(model_key)
        s = mcfg["slurm"]
        for dataset in datasets:
            n = _n_queries(dataset, args.num_queries)
            n = min(n, args.limit) if args.limit else n
            run_name = exp["name"] + (f"-limit{args.limit}" if args.limit else "")
            for variant in variants:
                metrics = (
                    paths.results_root()
                    / "runs"
                    / run_name
                    / model_key
                    / dataset
                    / variant
                    / f"seed{seed}"
                    / "metrics.json"
                )
                if metrics.exists() and not args.force:
                    print(
                        f"skip   {model_key:<20} {dataset:<14} {variant:<10} (metrics.json exists)"
                    )
                    continue
                walltime = _walltime(n, 1, args.seconds_per_query, args.safety)
                env = {
                    **os.environ,
                    "EXPERIMENT": exp["name"],
                    "MODEL": model_key,
                    "DATASET": dataset,
                    "VARIANTS": variant,
                    "EXTRA": " ".join(
                        filter(
                            None,
                            [
                                f"--seed {seed}",
                                f"--num-queries {args.num_queries}" if args.num_queries else "",
                                f"--limit {args.limit}" if args.limit else "",
                                "--force" if args.force else "",
                            ],
                        )
                    ),
                }
                partitions = (args.partition or s["partition"]).split(",")
                for partition in partitions:
                    cmd = [
                        "sbatch",
                        f"--job-name={run_name}-{model_key}-{dataset}-{variant}-{partition.removeprefix('gpu_')}",
                        f"--partition={partition}",
                        f"--gpus={s['gpus']}",
                        f"--mem={s['mem']}",
                        f"--cpus-per-task={s['cpus']}",
                        f"--time={walltime}",
                        "--export=ALL",
                        str(SBATCH_SCRIPT),
                    ]
                    print(
                        f"submit {model_key:<20} {dataset:<14} {variant:<10} {n:>5} queries, time {walltime}"
                    )
                    if args.dry_run:
                        print("   " + " ".join(cmd))
                        continue
                    subprocess.run(
                        cmd,
                        check=True,
                        env=env,
                        cwd=str(REPO_ROOT),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    submitted += 1
    print(f"{submitted} job(s) submitted" if not args.dry_run else "dry run, nothing submitted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
