"""Decode shuffled candidate lists and store every ranking.

One job per (model, dataset, variant). A variant (``psc.variants`` in the experiment config)
names the experiment class and the decoding pass: ``decoding: base`` is their uncalibrated
constrained decoding, ``decoding: capcal`` their calibrated one; ``experiment_type: extended``
selects :mod:`reproduction.reranking.extended`, for example ``id_scoring: sequence`` to score
every identifier together with its closing bracket. The run directory is
``results/runs/<experiment>[-limitN]/<model>/<dataset>/psc-k<k>[-<variant>]/seed<seed>/`` (no
suffix for the ``base`` variant) and holds ``shuffles.jsonl``, one line per query, appended as
queries finish so a job can resume. Aggregation and evaluation happen offline in
:mod:`reproduction.experiments.eval_psc`; position bias in
:mod:`reproduction.analysis.position_bias`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from reproduction import paths
from reproduction.config import load_experiment, load_model
from reproduction.data.loaders import load_instances
from reproduction.experiments.psc import shuffled_positions, to_original
from reproduction.experiments.run_upstream import (
    _fmt,
    acquire_lock,
    cached_revision,
    hardware_info,
    release_lock,
    select_queries,
)
from reproduction.experiments.upstream import (
    build_experiment_config,
    identifiers_to_positions,
    load_upstream,
    upstream_commit,
)
from reproduction.reranking.extended import make_experiment
from reproduction.utils import get_logger, write_json

log = get_logger(__name__)


def run_dir_for(
    experiment: str, model: str, dataset: str, k: int, seed: int, variant: str = "base"
) -> Path:
    """Every variant but ``base`` adds its name, so different runs never share a folder."""
    name = f"psc-k{k}" if variant == "base" else f"psc-k{k}-{variant}"
    return paths.results_root() / "runs" / experiment / model / dataset / name / f"seed{seed}"


def make_decoder(experiment, variant: dict[str, Any]) -> Callable[[str, list[str]], list[int]]:
    """The entry point of ``experiment`` that ``variant["decoding"]`` asks for."""
    decoding = variant.get("decoding", "base")
    if decoding == "base":
        return experiment.get_passage_generation
    if decoding == "capcal":
        bias_rate = float(variant.get("bias_rate", 2.0))

        def capcal(query_text: str, passages: list[str]) -> list[int]:
            return experiment.get_passage_logits_apply_bias_correction(
                query_text, passages, bias_rate
            )

        return capcal
    raise ValueError(f"unknown decoding {decoding!r}; use base or capcal")


def decode_shuffles(
    experiment,
    query_id: str,
    query_text: str,
    passages: Sequence[str],
    k: int,
    seed: int,
    decoder: Callable[[str, list[str]], list[int]] | None = None,
) -> dict[str, list[list[int]]]:
    """Decode ``k`` shuffles and map each ranking back to original positions.

    ``decoder`` defaults to their Base decoding (``get_passage_generation``).
    """
    decoder = decoder or experiment.get_passage_generation
    n = len(passages)
    out: dict[str, list[list[int]]] = {"permutations": [], "identifiers": [], "preferences": []}
    for shuffle in range(k):
        permutation = shuffled_positions(seed, query_id, shuffle, n)
        identifiers = decoder(query_text, [passages[p] for p in permutation])
        positions = identifiers_to_positions(identifiers, n)
        if sorted(positions) != list(range(n)):
            raise ValueError(f"query {query_id} shuffle {shuffle}: not a permutation")
        out["permutations"].append(permutation)
        out["identifiers"].append(list(identifiers))
        out["preferences"].append(to_original(positions, permutation))
    return out


def completed_queries(path: Path) -> set[str]:
    """Query ids already in ``path``; drops a partially written last line from a killed job."""
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    if lines:
        try:
            json.loads(lines[-1])
        except json.JSONDecodeError:
            lines.pop()
            path.write_text("".join(lines), encoding="utf-8")
    return {json.loads(line)["query_id"] for line in lines}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="table5")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-queries", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke test: first N queries")
    parser.add_argument(
        "--variant", default="base", help="name under psc.variants in the experiment config"
    )
    args = parser.parse_args(argv)

    cfg = load_experiment(args.experiment)
    model_cfg = load_model(args.model)
    rr = cfg["reranking"]
    seed = args.seed if args.seed is not None else int(rr["seed"])
    k = int(cfg["psc"]["k"])
    variants = cfg["psc"]["variants"]
    if args.variant not in variants:
        raise SystemExit(f"unknown variant {args.variant!r}; known: {sorted(variants)}")
    variant = dict(variants[args.variant])
    class_variant = {key: v for key, v in variant.items() if key != "decoding"}
    num_queries = args.num_queries if args.num_queries is not None else rr.get("num_queries")

    revision = cached_revision(model_cfg["repo_id"])
    if revision != model_cfg["revision"]:
        raise SystemExit(f"cached revision {revision} differs from {model_cfg['revision']}")

    api = load_upstream()
    api.set_seed(seed)
    instances = load_instances(args.dataset, depth=int(rr["pool_depth"]), top_k=int(rr["depth"]))
    instances = select_queries(instances, api, num_queries=num_queries, limit=args.limit, seed=seed)

    experiment_name = cfg["name"] + (f"-limit{args.limit}" if args.limit else "")
    run_dir = run_dir_for(experiment_name, args.model, args.dataset, k, seed, args.variant)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not acquire_lock(run_dir):
        log.info("%s is being computed by another job, skipping", run_dir)
        return 0

    try:
        output = run_dir / "shuffles.jsonl"
        done = completed_queries(output)
        pending = [inst for inst in instances if inst.query_id not in done]
        log.info(
            "%s: %d queries, %d already done, k=%d", args.dataset, len(instances), len(done), k
        )

        config = build_experiment_config(
            api,
            repo_id=model_cfg["repo_id"],
            reranking=rr,
            variant=class_variant,
            num_queries=len(instances),
            seed=seed,
            run_dir=run_dir,
        )
        experiment = make_experiment(api, class_variant, config)
        model, _, _ = experiment.load_model()
        if model is None:
            raise SystemExit("upstream load_model failed")
        decoder = make_decoder(experiment, variant)
        discard_trace = getattr(experiment, "take_trace", None)  # extended class only

        failed: list[str] = []
        started = time.perf_counter()
        with open(output, "a", encoding="utf-8") as out:
            for i, inst in enumerate(pending, start=1):
                t0 = time.perf_counter()
                try:
                    decoded: dict[str, Any] = decode_shuffles(
                        experiment,
                        inst.query_id,
                        inst.query_text,
                        [c.content() for c in inst.candidates],
                        k,
                        seed,
                        decoder,
                    )
                except (RuntimeError, ValueError):
                    log.exception("query %s failed", inst.query_id)
                    failed.append(inst.query_id)
                    continue
                finally:
                    if discard_trace:
                        discard_trace()  # per-step records are not needed here
                row = {
                    "query_id": inst.query_id,
                    "n_candidates": len(inst),
                    **decoded,
                    "seconds": round(time.perf_counter() - t0, 3),
                }
                out.write(json.dumps(row) + "\n")
                out.flush()
                elapsed = time.perf_counter() - started
                log.info(
                    "[%s/%s/%s] %d/%d done, %d left | %.1f s/query | elapsed %s | remaining ~%s",
                    args.model,
                    args.dataset,
                    run_dir.parent.name,
                    i,
                    len(pending),
                    len(pending) - i,
                    elapsed / i,
                    _fmt(elapsed),
                    _fmt(elapsed / i * (len(pending) - i)),
                )
        write_json(
            run_dir / "run.json",
            {
                "experiment": cfg["name"],
                "model": model_cfg["key"],
                "dataset": args.dataset,
                "k": k,
                "seed": seed,
                "variant": args.variant,
                "variant_spec": variant,
                "n_queries": len(instances),
                "n_failed": len(failed),
                "failed_query_ids": failed,
                "seconds_this_job": round(time.perf_counter() - started, 1),
                "upstream_commit": upstream_commit(),
                "hardware": hardware_info(),
            },
        )
    finally:
        release_lock(run_dir)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
