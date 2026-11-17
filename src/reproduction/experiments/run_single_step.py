"""Rank with the single-step reader (FIRST style) and a one-step CapCal; write Table 1 style runs.

One job per (model, dataset); variants come from ``variants`` of the experiment config, each
with ``template`` (first | capcal), ``alpha`` (adaptive | number) and ``keep_top``. Outputs
go to ``results/runs/<experiment>/<model>/<dataset>/<variant>/seed<seed>/`` in the same
files as :mod:`reproduction.experiments.run_upstream`, so ``aggregate`` and
``significance`` read them unchanged.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import time
from typing import Any

from reproduction.config import load_experiment, load_model
from reproduction.data.loaders import load_instances
from reproduction.evaluation.metrics import evaluate_run, per_query_metrics
from reproduction.experiments.run_upstream import (
    _fmt,
    _measures,
    _repo_commit,
    acquire_lock,
    cached_revision,
    hardware_info,
    release_lock,
    run_dir_for,
    select_queries,
    write_trec_run,
)
from reproduction.experiments.upstream import identifiers_to_positions, load_upstream
from reproduction.reranking.single_step import (
    SingleStepRanker,
    rank_query,
)
from reproduction.reranking.single_step import (
    load_model as load_weights,
)
from reproduction.utils import get_logger, write_json, write_jsonl

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="rq6")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-queries", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke test: first N queries")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_experiment(args.experiment)
    model_cfg = load_model(args.model)
    rr = cfg["reranking"]
    seed = args.seed if args.seed is not None else int(rr["seed"])
    num_queries = args.num_queries if args.num_queries is not None else rr.get("num_queries")
    names = args.variants or list(cfg["variants"])
    unknown = [v for v in names if v not in cfg["variants"]]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; known: {list(cfg['variants'])}")
    revision = cached_revision(model_cfg["repo_id"])
    if revision != model_cfg["revision"]:
        raise SystemExit(f"cached revision {revision} differs from {model_cfg['revision']}")

    api = load_upstream()  # for their seed routine and their prompt template
    api.set_seed(seed)
    prompt_format = api.ModelConfig().prompt_format
    instances = load_instances(args.dataset, depth=int(rr["pool_depth"]), top_k=int(rr["depth"]))
    instances = select_queries(instances, api, num_queries=num_queries, limit=args.limit, seed=seed)
    experiment_name = cfg["name"] + (f"-limit{args.limit}" if args.limit else "")
    measures = _measures(cfg["evaluation"]["measures"])

    loaded = None
    for name in names:
        variant = cfg["variants"][name]
        run_dir = run_dir_for(experiment_name, args.model, args.dataset, name, seed)
        if (run_dir / "metrics.json").exists() and not args.force:
            log.info("%s already has metrics.json, skipping", run_dir)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        if not acquire_lock(run_dir):
            log.info("%s is being computed by another job, skipping", run_dir)
            continue
        try:
            if loaded is None:
                loaded = load_weights(model_cfg["repo_id"])
            model, tokenizer = loaded
            ranker = SingleStepRanker(model, tokenizer, "cuda", variant.get("keep_top", 30))
            started = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
            rows, base_orders, capcal_orders, kept, failed = [], [], [], [], []
            t_start = time.perf_counter()
            tag = f"{args.model}/{args.dataset}/{name}"
            for i, inst in enumerate(instances, start=1):
                t0 = time.perf_counter()
                try:
                    out = rank_query(
                        ranker,
                        template=variant["template"],
                        prompt_format=prompt_format,
                        query=inst.query_text,
                        passages=[c.content() for c in inst.candidates],
                        placeholder=rr["placeholder"],
                        alpha=variant["alpha"],
                        max_length=int(rr["max_length"]),
                    )
                except RuntimeError:
                    log.exception("[%s] query %s failed", tag, inst.query_id)
                    failed.append(inst.query_id)
                    continue
                base_pos = identifiers_to_positions(out["base"].order, len(inst))
                capcal_pos = identifiers_to_positions(out["capcal"].order, len(inst))
                kept.append(inst)
                base_orders.append(base_pos)
                capcal_orders.append(capcal_pos)
                rows.append(
                    {
                        "query_id": inst.query_id,
                        "n_candidates": len(inst),
                        "base_identifiers": out["base"].order,
                        "capcal_identifiers": out["capcal"].order,
                        "base_doc_ids": [inst.candidates[p].doc_id for p in base_pos],
                        "capcal_doc_ids": [inst.candidates[p].doc_id for p in capcal_pos],
                        "base_complete": len(base_pos) == len(inst),
                        "capcal_complete": len(capcal_pos) == len(inst),
                        "scored_identifiers": out["base"].scored,
                        "first_token": out["first_token"],
                        "alpha": out["capcal"].alpha,
                        "entropy": out["capcal"].entropy,
                        # Full precision: rounding ties the tail and breaks offline re-ranking.
                        "real": {str(k): v for k, v in out["real"].items()},
                        "prior": {str(k): v for k, v in out["prior"].items()},
                        "seconds": round(time.perf_counter() - t0, 3),
                    }
                )
                elapsed = time.perf_counter() - t_start
                log.info(
                    "[%s] %d/%d done, %d left | %.1f s/query | elapsed %s | remaining ~%s",
                    tag, i, len(instances), len(instances) - i, elapsed / i, _fmt(elapsed),
                    _fmt(elapsed / i * (len(instances) - i)),
                )  # fmt: skip
            if not kept:
                raise RuntimeError(f"[{tag}] every query failed")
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
            write_trec_run(run_dir / "run_base.trec", kept, base_orders, f"base-{model_cfg['key']}")
            write_trec_run(
                run_dir / "run_capcal.trec", kept, capcal_orders, f"{name}-{model_cfg['key']}"
            )
            total = time.perf_counter() - t_start
            write_json(
                run_dir / "metrics.json",
                {
                    "experiment": cfg["name"],
                    "model": model_cfg["key"],
                    "dataset": args.dataset,
                    "variant": name,
                    "seed": seed,
                    "n_queries": len(kept),
                    "n_failed": len(failed),
                    "failed_query_ids": failed,
                    "seconds_total": round(total, 1),
                    "seconds_per_query": round(total / len(instances), 3),
                    "first_token_not_bracket": sum(
                        1 for r in rows if r["first_token"].strip() != "["
                    ),
                    "unscored_identifiers_total": sum(
                        len(inst) - r["scored_identifiers"]
                        for inst, r in zip(kept, rows, strict=True)
                    ),
                    "metrics": metrics,
                },
            )
            write_json(
                run_dir / "manifest.json",
                {
                    "started_at": started,
                    "finished_at": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
                    "repo_commit": _repo_commit(),
                    "model": {**model_cfg, "cached_revision": revision},
                    "variant": {name: variant},
                    "reranking": rr,
                    "hardware": hardware_info(),
                },
            )
        finally:
            release_lock(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
