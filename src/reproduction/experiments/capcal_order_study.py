"""Run and summarize paired CapCal candidate-order experiments as a reproduction module."""

import argparse
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, quantiles, stdev
from tempfile import TemporaryDirectory


VARIANT = "adaptive"
DEFAULT_SEEDS = (1, 2, 3, 4, 5)
QUERY_SAMPLE_SEED = 42


def study_dir(args):
    root = args.root
    if root is None:
        from reproduction.paths import results_root

        root = results_root() / "runs" / "table1-order"
    if args.query_cap is not None:
        size = f"sample{args.query_cap}-seed{QUERY_SAMPLE_SEED}"
    else:
        size = f"limit{args.limit}" if args.limit is not None else "full"
    return root / size / args.model / args.dataset / VARIANT


def sample_queries(instances, dataset, cap):
    """Select query IDs reproducibly, retaining the loader's query order."""
    ids = {inst.query_id for inst in instances}
    if len(ids) != len(instances):
        raise ValueError(f"Duplicate query IDs in {dataset}")
    if len(ids) <= cap:
        return instances
    rng = random.Random(f"{QUERY_SAMPLE_SEED}:{dataset}")
    selected = set(rng.sample(sorted(ids), cap))
    return [inst for inst in instances if inst.query_id in selected]


def run_order(args, directory):
    order_seed = args.order_seed
    destination = directory / ("original" if order_seed is None else f"seed{order_seed}")
    if destination.exists():
        raise ValueError(f"Run already exists: {destination}")

    from reproduction.config import load_experiment, load_model
    from reproduction.data.loaders import load_instances
    from reproduction.experiments.psc import shuffled_positions
    from reproduction.experiments.run_upstream import cached_revision, run_variant
    from reproduction.experiments.upstream import (
        RecordingMetrics,
        build_experiment_config,
        load_upstream,
        strip_digit_space_tokens,
    )
    from reproduction.utils import write_jsonl

    config = load_experiment("table1")
    model_config = load_model(args.model)
    reranking = config["reranking"]
    inference_seed = int(reranking["seed"])
    if cached_revision(model_config["repo_id"]) != model_config["revision"]:
        raise ValueError(f"The cached model revision does not match the pin for {args.model}")

    instances = load_instances(args.dataset, depth=int(reranking["pool_depth"]), top_k=int(reranking["depth"]))
    if args.query_cap is not None:
        instances = sample_queries(instances, args.dataset, args.query_cap)
    elif args.limit is not None:
        instances = instances[:args.limit]
    if not instances:
        raise ValueError(f"No queries found for {args.dataset}")
    if order_seed is not None:
        instances = [
            inst.reordered(shuffled_positions(order_seed, inst.query_id, 0, len(inst)))
            for inst in instances
        ]

    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=directory) as staging:
        output = Path(staging)
        write_jsonl(output / "candidate_order.jsonl", (
            {"query_id": inst.query_id, "doc_ids": inst.doc_ids} for inst in instances
        ))
        api = load_upstream()
        api.set_seed(inference_seed)
        settings = config["variants"][VARIANT]
        upstream_config = build_experiment_config(
            api, repo_id=model_config["repo_id"], reranking=reranking, variant=settings,
            num_queries=len(instances), seed=inference_seed, run_dir=output,
        )
        experiment = api.experiment_class(settings["experiment_type"])(upstream_config)
        model, _, _ = experiment.load_model()
        if model is None:
            raise RuntimeError("The upstream reranker could not load the model")
        if model_config.get("strip_digit_space_token"):
            strip_digit_space_tokens(experiment)
        run_variant(
            api=api, experiment=experiment, ir_metrics=RecordingMetrics(
                api.create_ir_metrics(list(config["evaluation"]["k_values"]))
            ), instances=instances, exp_cfg=config, model_cfg=model_config, variant_name=VARIANT,
            seed=inference_seed, run_dir=output, started=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        (output / "order_study.json").write_text(json.dumps({
            "order_seed": order_seed, "inference_seed": inference_seed,
            "query_cap": args.query_cap,
            "query_sample_seed": QUERY_SAMPLE_SEED if args.query_cap is not None else None,
        }) + "\n", encoding="utf-8")
        output.rename(destination)
    return destination


def by_query(path):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            query_id = row["query_id"]
            if query_id in rows:
                raise ValueError(f"Duplicate query in {path}: {query_id}")
            rows[query_id] = row
    return rows


def bootstrap_ci(deltas, *, resamples=10_000):
    rng = random.Random(42)
    n = len(deltas)
    draws = [sum(rng.choices(deltas, k=n)) / n for _ in range(resamples)]
    cutoffs = quantiles(draws, n=40, method="inclusive")
    return [cutoffs[0], cutoffs[-1]]


def load_order_conditions(directory, seeds):
    """Read and validate the original order and the requested shuffles."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Report requires at least two distinct shuffle seeds")
    conditions = {}
    seen_orders = set()
    for seed in (None, *seeds):
        name = "original" if seed is None else f"seed{seed}"
        run = directory / name
        metadata = json.loads((run / "order_study.json").read_text(encoding="utf-8"))
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        if metadata["order_seed"] != seed or metadata["inference_seed"] != manifest["seed"]:
            raise ValueError(f"Seed metadata does not match {run}")
        identity = {key: manifest[key] for key in (
            "seed", "model", "variant", "data", "experiment_config", "repo_commit", "upstream_commit",
        )}
        identity["query_sampling"] = {key: metadata.get(key) for key in ("query_cap", "query_sample_seed")}
        orders = {qid: tuple(row["doc_ids"]) for qid, row in by_query(run / "candidate_order.jsonl").items()}
        rows = by_query(run / "per_query.jsonl")
        rankings = by_query(run / "rankings.jsonl")
        if rows.keys() != rankings.keys() or not rows.keys() <= orders.keys():
            raise ValueError(f"Query IDs disagree between input, scores, and rankings in {run}")
        complete = {
            qid: row for qid, row in rows.items()
            if rankings[qid]["base_complete"] and rankings[qid]["capcal_complete"]
        }
        if seed is None:
            original, reference = orders, identity
        elif identity != reference or orders.keys() != original.keys() or any(
            sorted(order) != sorted(original[qid]) for qid, order in orders.items()
        ):
            raise ValueError(f"Inputs, model, or evaluation configuration changed in {run}")
        signature = tuple(sorted(orders.items()))
        if signature in seen_orders:
            raise ValueError(f"Candidate ordering duplicates another condition in {run}")
        seen_orders.add(signature)
        conditions[name] = orders, complete
    return conditions, reference


def summarize_orders(directory, seeds, scope, *, resamples=10_000):
    """Use the same successfully scored queries in every condition."""
    conditions, reference = load_order_conditions(directory, seeds)
    original = conditions["original"][0]
    shared = sorted(set.intersection(*(set(scores) for _, scores in conditions.values())))
    if len(shared) < 2:
        raise ValueError("Fewer than two complete paired queries shared by all conditions")
    order_summaries, shuffled_deltas = {}, []
    for name, (orders, scores) in conditions.items():
        changed = sum(order != original[qid] for qid, order in orders.items())
        base = [scores[qid][f"{scope}_base_nDCG@10"] for qid in shared]
        capcal = [scores[qid][f"{scope}_capcal_nDCG@10"] for qid in shared]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (*base, *capcal)):
            raise ValueError(f"Invalid nDCG@10 in {directory / name}")
        deltas = [calibrated - baseline for baseline, calibrated in zip(base, capcal, strict=True)]
        order_summaries[name] = dict(
            complete_queries=len(scores), changed_candidate_orders=changed,
            baseline_mean=mean(base), capcal_mean=mean(capcal), mean_gain=mean(deltas),
        )
        if name == "original":
            order_summaries[name]["query_bootstrap_95_ci"] = bootstrap_ci(deltas, resamples=resamples)
        else:
            shuffled_deltas.append(deltas)

    query_means = [mean(values) for values in zip(*shuffled_deltas, strict=True)]
    return dict(
        scope=scope, metric="nDCG@10", input_queries=len(original), paired_queries=len(shared),
        excluded_queries=len(original) - len(shared), inference_seed=reference["seed"], conditions=order_summaries,
        **reference["query_sampling"],
        shuffled_mean_gain=mean(query_means),
        shuffled_query_bootstrap_95_ci=bootstrap_ci(query_means, resamples=resamples),
        shuffle_seed_sd=stdev(mean(deltas) for deltas in shuffled_deltas),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("run", "report"):
        command = modes.add_parser(mode)
        command.add_argument("--dataset", required=True)
        command.add_argument("--model", default="qwen3-0.6b")
        size = command.add_mutually_exclusive_group()
        size.add_argument("--limit", type=int, help="Use the same first N queries in every condition")
        size.add_argument("--query-cap", type=int, help="Use a fixed random sample of up to N queries")
        command.add_argument("--root", type=Path, help="Defaults to the project's results/runs/table1-order")
    modes.choices["run"].add_argument("--order-seed", type=int, help="Omit for original candidate order")
    modes.choices["report"].add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    modes.choices["report"].add_argument("--scope", choices=("standard", "pool"), default="standard")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least one")
    if args.query_cap is not None and args.query_cap < 1:
        parser.error("--query-cap must be at least one")
    directory = study_dir(args)
    try:
        if args.mode == "run":
            print(run_order(args, directory))
        else:
            print(json.dumps(summarize_orders(directory, args.seeds, args.scope), indent=2))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
