"""Read letter probabilities on shuffled real candidate lists (one job per model).

For every query of each dataset, the BM25 top-``n`` list is shuffled ``k`` times
(:func:`reproduction.analysis.shuffle_prior.shuffles`, seeded by seed, dataset and query) and
read with the single-step reader. All letter probabilities are stored, so the priors of
:mod:`reproduction.analysis.shuffle_prior` are estimated offline by
:mod:`reproduction.experiments.eval_shuffle_prior`.

Outputs, per dataset: ``results/runs/<experiment>/<model>/<dataset>/<template>/seed<seed>/``
with ``shuffles.jsonl`` (one row per query and shuffle) and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import time

from reproduction.analysis.shuffle_prior import shuffles
from reproduction.config import load_experiment, load_model
from reproduction.data.loaders import load_instances
from reproduction.data.schema import RankingInstance
from reproduction.experiments.run_position_test import read_letters
from reproduction.experiments.run_upstream import (
    _fmt,
    _repo_commit,
    acquire_lock,
    cached_revision,
    hardware_info,
    release_lock,
    run_dir_for,
)
from reproduction.experiments.upstream import load_upstream
from reproduction.reranking.single_step import SingleStepRanker, build_prompt
from reproduction.reranking.single_step import load_model as load_weights
from reproduction.utils import get_logger, write_json, write_jsonl

log = get_logger(__name__)


def read_shuffles(
    ranker: SingleStepRanker,
    inst: RankingInstance,
    *,
    k: int,
    seed: int,
    template: str,
    prompt_format: str,
    max_length: int,
    keep_top: int,
) -> list[dict]:
    """One row per shuffle: the order shown (doc ids) and every letter's probability."""
    n = len(inst.candidates)
    rows = []
    for s, order in enumerate(shuffles(n, k, f"{seed}:{inst.dataset}:{inst.query_id}")):
        shown = [inst.candidates[j] for j in order]
        prompt = build_prompt(
            template, ranker.tokenizer, prompt_format, inst.query_text, [c.content() for c in shown]
        )
        real, kept, first = read_letters(ranker, prompt, n, max_length, keep_top)
        rows.append({
            "query_id": inst.query_id, "shuffle": s, "doc_ids": [c.doc_id for c in shown],
            "first_token": first, "real": {str(i): p for i, p in real.items()}, "kept": kept,
        })  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="rq6-prior")
    parser.add_argument("--model", required=True)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke test: first N queries")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_experiment(args.experiment)
    model_cfg = load_model(args.model)
    rr, sh = cfg["reranking"], cfg["shuffle"]
    seed, n, k = int(rr["seed"]), int(sh["n"]), int(sh["k"])
    revision = cached_revision(model_cfg["repo_id"])
    if revision != model_cfg["revision"]:
        raise SystemExit(f"cached revision {revision} differs from {model_cfg['revision']}")
    api = load_upstream()
    api.set_seed(seed)
    prompt_format = api.ModelConfig().prompt_format
    experiment_name = cfg["name"] + (f"-limit{args.limit}" if args.limit else "")

    loaded = None
    for dataset in args.datasets or sh["datasets"]:
        run_dir = run_dir_for(experiment_name, args.model, dataset, rr["template"], seed)
        if (run_dir / "manifest.json").exists() and not args.force:
            log.info("%s already done, skipping", run_dir)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        if not acquire_lock(run_dir):
            log.info("%s is being computed by another job, skipping", run_dir)
            continue
        try:
            instances = load_instances(dataset, depth=int(rr["pool_depth"]), top_k=n)
            short = [i.query_id for i in instances if len(i.candidates) < n]
            instances = [i for i in instances if len(i.candidates) == n]
            if short:
                log.warning("%s: %d queries with fewer than %d candidates skipped", dataset,
                            len(short), n)  # fmt: skip
            instances = instances[: args.limit] if args.limit else instances
            if loaded is None:
                loaded = load_weights(model_cfg["repo_id"])
            model, tokenizer = loaded
            ranker = SingleStepRanker(model, tokenizer, "cuda", int(rr["keep_top"]))
            started = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
            rows: list[dict] = []
            t_start = time.perf_counter()
            for i, inst in enumerate(instances, start=1):
                rows += read_shuffles(
                    ranker, inst, k=k, seed=seed, template=rr["template"],
                    prompt_format=prompt_format, max_length=int(rr["max_length"]),
                    keep_top=int(rr["keep_top"]),
                )  # fmt: skip
                elapsed = time.perf_counter() - t_start
                log.info(
                    "[%s/%s] %d/%d queries | %.1f s/query | remaining ~%s",
                    args.model, dataset, i, len(instances), elapsed / i,
                    _fmt(elapsed / i * (len(instances) - i)),
                )  # fmt: skip
            write_jsonl(run_dir / "shuffles.jsonl", rows)
            write_json(
                run_dir / "manifest.json",
                {
                    "experiment": cfg["name"],
                    "model": {**model_cfg, "cached_revision": revision},
                    "dataset": dataset,
                    "queries_used": len(instances),
                    "queries_skipped_short": short,
                    "first_token_not_bracket": sum(
                        1 for r in rows if r["first_token"].strip() != "["
                    ),
                    "seconds_total": round(time.perf_counter() - t_start, 1),
                    "started_at": started,
                    "finished_at": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
                    "repo_commit": _repo_commit(),
                    "reranking": rr,
                    "shuffle": sh,
                    "hardware": hardware_info(),
                },
            )
        finally:
            release_lock(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
