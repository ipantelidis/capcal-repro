#!/usr/bin/env python
"""Submit one stage of the family-bias experiment (configs/experiments/family-bias.yaml).

    python scripts/slurm/submit_family_bias.py --stage pilot --dry-run   # look first
    python scripts/slurm/submit_family_bias.py --stage pilot             # ~100-170 SBU
    python scripts/slurm/submit_family_bias.py --stage dl                # ~3,300-4,500 SBU
    python scripts/slurm/submit_family_bias.py --stage beir              # later, ~10,000 SBU
    python scripts/slurm/submit_family_bias.py --stage pilot --status    # what finished, SBU used

Stages:
    pilot  DL19, first 5 queries, every (model, variant) of the plan. Results go to
           results/runs/family-bias-limit5, never mixed with the real runs. Checks that every
           model loads, decodes and writes traces, and measures seconds per query.
    dl     DL19-DL23, all 308 queries: the runs the analysis needs.
    beir   the five BEIR sets of Table 1, 500 sampled queries each, as the authors do.

Each (model, dataset, variant) is one job, submitted by scripts/slurm/submit_table1.py with
the resources of configs/models/<key>.yaml. Jobs whose metrics.json exists are skipped, so
re-running a stage only submits what is missing or failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from submit_table1 import main as submit  # noqa: E402

from reproduction import paths  # noqa: E402
from reproduction.config import load_experiment  # noqa: E402

EXPERIMENT = "family-bias"
BEIR = ["covid-authors", "climate-fever-authors", "nfcorpus-authors", "arguana-authors", "fiqa"]

# Seconds per query and variant on one H100, for the wall-time request only (the job is
# billed for the time it really uses). `authors`: Qwen3-4B and Qwen3-8B Table 1 runs took
# 24-26 s on DL and 28-34 s on BEIR. `sequence` makes about twice as many small forward
# passes per step; 45 s is a guess until the pilot measures it.
SECONDS = {"authors": 30.0, "sequence": 45.0, "sequence-single": 45.0}
BEIR_FACTOR = 1.4  # longer passages
SBU_PER_GPU_HOUR = 192  # gpu_h100, one GPU (REPRODUCTION_LOG, 2026-11-04)


def jobs(stage: str, models: list[str] | None) -> list[tuple[str, list[str], str, list[str]]]:
    """(model, datasets, variant, extra submit_table1 arguments) for every job group."""
    exp = load_experiment(EXPERIMENT)
    plan = exp["plan"]
    unknown = set(models or []) - set(plan)
    if unknown:
        raise SystemExit(f"unknown model(s) {sorted(unknown)}; plan: {sorted(plan)}")
    if stage == "pilot":
        datasets, extra, factor = ["dl19-qrels"], ["--limit", "5"], 1.0
    elif stage == "dl":
        datasets, extra, factor = list(exp["datasets"]), [], 1.0
    else:
        datasets, extra, factor = BEIR, ["--num-queries", "500"], BEIR_FACTOR
    out = []
    for model in models or plan:
        for variant in plan[model]:
            spq = SECONDS[variant] * factor
            out.append((model, datasets, variant, [*extra, "--seconds-per-query", f"{spq:g}"]))
    return out


def status(stage: str, models: list[str] | None) -> int:
    """One line per planned run: done / running / missing, with time and scores."""
    exp = EXPERIMENT + ("-limit5" if stage == "pilot" else "")
    seconds, done, total = 0.0, 0, 0
    print(f"{'model':<26}{'dataset':<23}{'variant':<10}{'state':<9}{'n':>4}{'fail':>5}"
          f"{'s/query':>9}{'base':>7}{'capcal':>8}")  # fmt: skip
    for model, datasets, variant, _ in jobs(stage, models):
        for dataset in datasets:
            total += 1
            run = paths.results_root() / "runs" / exp / model / dataset / variant / "seed42"
            line = f"{model:<26}{dataset:<23}{variant:<10}"
            if (run / "metrics.json").exists():
                m = json.loads((run / "metrics.json").read_text())
                pool = m["metrics"]["pool"]
                seconds += m["seconds_total"]
                done += 1
                print(f"{line}{'done':<9}{m['n_queries']:>4}{m['n_failed']:>5}"
                      f"{m['seconds_per_query']:>9.1f}{pool['base']['nDCG@10']:>7.3f}"
                      f"{pool['capcal']['nDCG@10']:>8.3f}")  # fmt: skip
            else:
                print(f"{line}{'running' if (run / 'RUNNING').exists() else 'missing'}")
    hours = seconds / 3600
    print(f"\n{done}/{total} runs done; {hours:.1f} GPU hours of decoding, about "
          f"{hours * SBU_PER_GPU_HOUR:.0f} SBU plus model loading")  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", required=True, choices=["pilot", "dl", "beir"])
    parser.add_argument("--models", nargs="+", default=None, help="subset of the plan")
    parser.add_argument("--dry-run", action="store_true", help="print the sbatch commands only")
    parser.add_argument("--force", action="store_true", help="rerun runs that have metrics.json")
    parser.add_argument("--status", action="store_true", help="report progress, submit nothing")
    args = parser.parse_args(argv)
    if args.status:
        return status(args.stage, args.models)

    for model, datasets, variant, extra in jobs(args.stage, args.models):
        submit(
            [
                "--experiment", EXPERIMENT,
                "--models", model,
                "--datasets", *datasets,
                "--variants", variant,
                *extra,
                *(["--dry-run"] if args.dry_run else []),
                *(["--force"] if args.force else []),
            ]
        )  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
