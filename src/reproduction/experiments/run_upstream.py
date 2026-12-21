"""Run the authors' CapCal code, unmodified, on our standard candidate pools.

    python -m reproduction.experiments.run_upstream --experiment table1 \
        --model qwen3-0.6b --dataset dl19 [--variants fixed-1.5 adaptive] \
        [--limit 5] [--num-queries 500] [--seed 42] [--force]

For every variant the authors' experiment class is instantiated with the configuration
their released scripts use, their ``process_single_query`` is called once per query, and
the two rankings it produces (uncalibrated "base" and calibrated "capcal") are captured.
Outputs go to ``results/runs/<experiment>/<model>/<dataset>/<variant>/seed<seed>/``:

    rankings.jsonl    per query: base and capcal rankings as doc ids and positions, seconds
    per_query.jsonl   per query: metrics under both scorers (for paired tests)
    metrics.json      aggregate metrics under both scorers, timing, determinism check
    run_base.trec     TREC run files (full-qrels evaluation with any tool)
    run_capcal.trec
    trace.jsonl.gz    extended variants only: every decoding step of both passes
                      (candidates, P(d|x), P(d|x_empty), entropy, alpha, choice)
    upstream/         the authors' own outputs (bias_results.csv, evaluation_report.json, log)
    manifest.json     config snapshot, commits, model revision, data checksums, hardware

Progress is logged once per query with elapsed time and an estimate of the remaining time.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from reproduction import __version__, paths
from reproduction.config import load_experiment, load_model
from reproduction.data.loaders import load_instances
from reproduction.data.schema import RankingInstance
from reproduction.evaluation.metrics import evaluate_run, per_query_metrics, to_run
from reproduction.experiments.upstream import (
    RecordingMetrics,
    build_experiment_config,
    identifiers_to_positions,
    load_upstream,
    strip_digit_space_tokens,
    to_base_query,
    upstream_commit,
    use_bare_label_tokens,
)
from reproduction.reranking.extended import make_experiment
from reproduction.utils import get_logger, write_json, write_jsonl
from reproduction.utils.io import read_json

log = get_logger(__name__)


# --------------------------------------------------------------------------- helpers
def _job_alive(job_id: str) -> bool:
    """True if ``job_id`` is a SLURM job that is still running."""
    if not job_id.isdigit():
        return False  # lock written outside SLURM (pid@host): treat as stale
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-o", "%T"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.stdout.strip() in {"RUNNING", "CONFIGURING", "COMPLETING"}


def acquire_lock(run_dir: Path) -> bool:
    """Claim ``run_dir`` for this job; False if another live job already works on it.

    The same (model, dataset, variant) may be queued on several partitions to start as
    early as possible; whichever copy starts first takes the lock and the others exit.
    """
    lock = run_dir / "RUNNING"
    me = os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}@{platform.node()}")
    if lock.exists():
        holder = lock.read_text().strip()
        if holder != me and _job_alive(holder):
            return False
    lock.write_text(me)
    return True


def release_lock(run_dir: Path) -> None:
    (run_dir / "RUNNING").unlink(missing_ok=True)


def run_dir_for(experiment: str, model: str, dataset: str, variant: str, seed: int) -> Path:
    return paths.results_root() / "runs" / experiment / model / dataset / variant / f"seed{seed}"


def cached_revision(repo_id: str) -> str | None:
    """Revision the Hugging Face cache resolves ``repo_id`` to (what their loader will load)."""
    repo_dir = paths.hf_home() / "hub" / f"models--{repo_id.replace('/', '--')}"
    ref = repo_dir / "refs" / "main"
    if ref.exists():
        return ref.read_text().strip()
    snapshots = (
        [p.name for p in (repo_dir / "snapshots").glob("*")]
        if (repo_dir / "snapshots").exists()
        else []
    )
    return snapshots[0] if len(snapshots) == 1 else None


def select_queries(
    instances: list[RankingInstance], api, *, num_queries: int | None, limit: int | None, seed: int
) -> list[RankingInstance]:
    """Mirror upstream ``load_test_data``: seed, then ``random.sample`` if there are too many.

    ``limit`` (smoke tests) takes the first N queries instead, without sampling.
    """
    if limit is not None:
        return instances[:limit]
    if num_queries is not None and len(instances) > num_queries:
        api.set_seed(seed)  # their set_seed: seeds python's random before the sample
        return random.sample(instances, num_queries)
    return instances


def write_trec_run(
    path: Path, instances: list[RankingInstance], orders: list[list[int]], tag: str
) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for inst, order in zip(instances, orders, strict=True):
            for rank, (doc_id, score) in enumerate(to_run(inst, order).items(), start=1):
                fh.write(f"{inst.query_id} Q0 {doc_id} {rank} {score:.1f} {tag}\n")


def data_checksums(dataset: str, pool_depth: int) -> dict[str, Any]:
    manifest = read_json(paths.manifest_path()) if paths.manifest_path().exists() else {}
    return {
        "candidates": manifest.get("candidates", {}).get(f"{dataset}_top{pool_depth}"),
        "qrels": manifest.get("qrels", {}).get(dataset),
    }


def hardware_info() -> dict[str, Any]:
    import torch
    import transformers

    info: dict[str, Any] = {
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return info


def _fmt(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


# ------------------------------------------------------------------------ one variant
def run_variant(
    *,
    api,
    experiment,
    ir_metrics: RecordingMetrics,
    instances: list[RankingInstance],
    exp_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    variant_name: str,
    seed: int,
    run_dir: Path,
    started: str,
) -> dict[str, Any]:
    dataset = instances[0].dataset
    n = len(instances)
    tag = f"{model_cfg['key']}/{dataset}/{variant_name}"
    results: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    base_orders: list[list[int]] = []
    capcal_orders: list[list[int]] = []
    kept: list[RankingInstance] = []
    failed: list[str] = []
    traces: list[dict[str, Any]] = []
    take_trace = getattr(experiment, "take_trace", None)  # extended variants only
    t_start = time.perf_counter()

    for i, inst in enumerate(instances, start=1):
        query = to_base_query(api, inst)
        t0 = time.perf_counter()
        result = experiment.process_single_query(query, ir_metrics)  # their code, unchanged
        seconds = time.perf_counter() - t0
        recorded = ir_metrics.take()
        trace = take_trace() if take_trace else None
        if result is None or recorded is None:
            failed.append(inst.query_id)
            log.warning(
                "[%s] query %s failed inside upstream code (see upstream.log)", tag, inst.query_id
            )
        else:
            base_ids, capcal_ids = recorded
            base_pos = identifiers_to_positions(base_ids, len(inst))
            capcal_pos = identifiers_to_positions(capcal_ids, len(inst))
            results.append(result)
            kept.append(inst)
            base_orders.append(base_pos)
            capcal_orders.append(capcal_pos)
            rows.append(
                {
                    "query_id": inst.query_id,
                    "n_candidates": len(inst),
                    "base_identifiers": base_ids,
                    "capcal_identifiers": capcal_ids,
                    "base_doc_ids": [inst.candidates[p].doc_id for p in base_pos],
                    "capcal_doc_ids": [inst.candidates[p].doc_id for p in capcal_pos],
                    "base_complete": len(base_pos) == len(inst),
                    "capcal_complete": len(capcal_pos) == len(inst),
                    "seconds": round(seconds, 3),
                }
            )
            if trace:
                traces.append({"query_id": inst.query_id, **trace})
        elapsed = time.perf_counter() - t_start
        per_query = elapsed / i
        log.info(
            "[%s] %d/%d done, %d left | %.1f s/query | elapsed %s | remaining ~%s",
            tag,
            i,
            n,
            n - i,
            per_query,
            _fmt(elapsed),
            _fmt(per_query * (n - i)),
        )
    total_seconds = time.perf_counter() - t_start

    if not kept:
        raise RuntimeError(
            f"[{tag}] every query failed; see {run_dir / 'upstream' / 'upstream.log'}"
        )

    # Their native outputs (CSV / JSON / summary) via their own save_results.
    experiment.save_results(results, str(run_dir / "upstream"), ir_metrics)

    # Our evaluation of the captured rankings, both conventions.
    measures = _measures(exp_cfg["evaluation"]["measures"])
    metrics: dict[str, Any] = {}
    per_query: dict[str, Any] = {}
    for scorer, pool in (("standard", "full"), ("pool", "candidates")):
        metrics[scorer] = {
            "base": evaluate_run(kept, base_orders, measures=measures, pool=pool),
            "capcal": evaluate_run(kept, capcal_orders, measures=measures, pool=pool),
        }
        per_query[scorer] = {
            "base": per_query_metrics(kept, base_orders, measures=measures, pool=pool),
            "capcal": per_query_metrics(kept, capcal_orders, measures=measures, pool=pool),
        }

    write_jsonl(run_dir / "rankings.jsonl", rows)
    write_jsonl(
        run_dir / "per_query.jsonl",
        (
            {
                "query_id": inst.query_id,
                **{
                    f"{scorer}_{system}_{m}": v
                    for scorer in per_query
                    for system in ("base", "capcal")
                    for m, v in per_query[scorer][system][inst.query_id].items()
                },
            }
            for inst in kept
        ),
    )
    if traces:
        with gzip.open(run_dir / "trace.jsonl.gz", "wt", encoding="utf-8") as fh:
            for row in traces:
                fh.write(json.dumps(row) + "\n")
    write_trec_run(run_dir / "run_base.trec", kept, base_orders, f"base-{model_cfg['key']}")
    write_trec_run(
        run_dir / "run_capcal.trec", kept, capcal_orders, f"{variant_name}-{model_cfg['key']}"
    )

    summary = {
        "experiment": exp_cfg["name"],
        "model": model_cfg["key"],
        "dataset": dataset,
        "variant": variant_name,
        "seed": seed,
        "n_queries": len(kept),
        "n_failed": len(failed),
        "failed_query_ids": failed,
        "seconds_total": round(total_seconds, 1),
        "seconds_per_query": round(total_seconds / n, 3),
        "metrics": metrics,
    }
    write_json(run_dir / "metrics.json", summary)
    write_json(
        run_dir / "manifest.json",
        {
            "started_at": started,
            "finished_at": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
            "reproduction_version": __version__,
            "repo_commit": _repo_commit(),
            "upstream_commit": upstream_commit(),
            "model": {**model_cfg, "cached_revision": cached_revision(model_cfg["repo_id"])},
            "experiment_config": {k: v for k, v in exp_cfg.items() if k != "paper"},
            "variant": {variant_name: exp_cfg["variants"][variant_name]},
            "seed": seed,
            "data": data_checksums(dataset, int(exp_cfg["reranking"]["pool_depth"])),
            "hardware": hardware_info(),
            "n_queries": len(kept),
            "seconds_total": round(total_seconds, 1),
        },
    )
    s, p = metrics["standard"], metrics["pool"]
    log.info(
        "[%s] done in %s | nDCG@10 standard base %.4f capcal %.4f | pool base %.4f capcal %.4f",
        tag,
        _fmt(total_seconds),
        s["base"]["nDCG@10"],
        s["capcal"]["nDCG@10"],
        p["base"]["nDCG@10"],
        p["capcal"]["nDCG@10"],
    )
    return {"base_orders": base_orders, "summary": summary}


def _measures(names: list[str]):
    import ir_measures

    return [ir_measures.parse_measure(n) for n in names]


def _repo_commit() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", str(paths.REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# --------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--experiment", default="table1", help="name of configs/experiments/<name>.yaml"
    )
    parser.add_argument("--model", required=True, help="key of configs/models/<key>.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--variants", nargs="*", default=None, help="subset of the experiment's variants"
    )
    parser.add_argument("--seed", type=int, default=None, help="override reranking.seed")
    parser.add_argument(
        "--num-queries",
        type=int,
        default=None,
        help="subsample like upstream (random.sample after seeding)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="smoke test: only the first N queries"
    )
    parser.add_argument(
        "--force", action="store_true", help="recompute variants that already have metrics.json"
    )
    args = parser.parse_args(argv)

    exp_cfg = load_experiment(args.experiment)
    model_cfg = load_model(args.model)
    rr = exp_cfg["reranking"]
    seed = args.seed if args.seed is not None else int(rr["seed"])
    num_queries = args.num_queries if args.num_queries is not None else rr.get("num_queries")
    variant_names = args.variants or list(exp_cfg["variants"])
    unknown = [v for v in variant_names if v not in exp_cfg["variants"]]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; known: {list(exp_cfg['variants'])}")
    if args.model not in exp_cfg["models"]:
        log.warning(
            "model %s is not listed in experiment %s; running anyway", args.model, exp_cfg["name"]
        )

    revision = cached_revision(model_cfg["repo_id"])
    if revision != model_cfg["revision"]:
        raise SystemExit(
            f"cached revision of {model_cfg['repo_id']} is {revision}, config pins {model_cfg['revision']}; "
            "run `repro-download models` or fix the config"
        )

    api = load_upstream()
    api.set_seed(seed)  # as their main.py does before loading the model
    instances = load_instances(args.dataset, depth=int(rr["pool_depth"]), top_k=int(rr["depth"]))
    if not instances:
        raise SystemExit(
            f"{args.dataset}: 0 queries loaded. The candidate file is empty or none of its "
            "queries has qrels; check the files under data/candidates, data/qrels and "
            f"data/queries, then `repro-download candidates --datasets {args.dataset} --force`."
        )
    instances = select_queries(instances, api, num_queries=num_queries, limit=args.limit, seed=seed)
    log.info(
        "%s: %d queries x %d candidates, variants %s, seed %d",
        args.dataset,
        len(instances),
        int(rr["depth"]),
        variant_names,
        seed,
    )

    ir_metrics = RecordingMetrics(api.create_ir_metrics(list(exp_cfg["evaluation"]["k_values"])))
    started = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
    loaded = None  # (model, tokenizer, device) shared across variants
    base_reference: list[list[int]] | None = None
    determinism_ok = True

    for name in variant_names:
        # Smoke runs (--limit) go to a separate folder so they never mix with real results.
        exp_name = exp_cfg["name"] + (f"-limit{args.limit}" if args.limit else "")
        run_dir = run_dir_for(exp_name, args.model, args.dataset, name, seed)
        if (run_dir / "metrics.json").exists() and not args.force:
            log.info("%s already has metrics.json, skipping (use --force to rerun)", run_dir)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        if not acquire_lock(run_dir):
            log.info(
                "%s is being computed by job %s, skipping",
                run_dir,
                (run_dir / "RUNNING").read_text().strip(),
            )
            continue
        config = build_experiment_config(
            api,
            repo_id=model_cfg["repo_id"],
            reranking=rr,
            variant=exp_cfg["variants"][name],
            num_queries=len(instances),
            seed=seed,
            run_dir=run_dir,
        )
        experiment = make_experiment(api, exp_cfg["variants"][name], config)
        if loaded is None:
            model, tokenizer, device = experiment.load_model()  # their loader (fp32, .to(cuda))
            if model is None:
                raise SystemExit("upstream load_model failed; see the log above")
            loaded = (model, tokenizer, device)
        else:
            # Same weights, same eval mode: hand the already loaded model to the next
            # variant instead of re-reading it from disk, then let their class build its
            # identifier token tables exactly as load_model would.
            experiment.model, experiment.tokenizer, experiment.resolved_device = loaded
            experiment.use_vllm = False
            experiment.pre_cache_token_ids()
        if model_cfg.get("strip_digit_space_token"):
            changed = strip_digit_space_tokens(experiment)
            log.info("removed the leading space token from %d identifier entries", changed)
            relabelled = use_bare_label_tokens(experiment)
            if relabelled:
                log.info("switched %d letter labels to their bare tokens", relabelled)
        if hasattr(experiment, "check_digit_table") and experiment.spec.id_scoring == "upstream":
            # Fail here: inside their per-query try/except it would only fail every query.
            experiment.check_digit_table()

        try:
            out = run_variant(
                api=api,
                experiment=experiment,
                ir_metrics=ir_metrics,
                instances=instances,
                exp_cfg=exp_cfg,
                model_cfg=model_cfg,
                variant_name=name,
                seed=seed,
                run_dir=run_dir,
                started=started,
            )
        finally:
            release_lock(run_dir)
        if base_reference is None:
            base_reference = out["base_orders"]
        elif out["base_orders"] != base_reference:
            determinism_ok = False
            log.warning(
                "base rankings differ between variants (expected identical: greedy decoding)"
            )
        _annotate(run_dir / "metrics.json", {"base_identical_across_variants": determinism_ok})

    return 0


def _annotate(path: Path, extra: dict[str, Any]) -> None:
    data = json.loads(path.read_text())
    data.update(extra)
    write_json(path, data)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
