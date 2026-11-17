"""Run the controlled position test with the single-step reader (one job per model).

For each query (see :mod:`reproduction.analysis.position_test`) the placeholder prior is read
once, since a list of identical placeholders does not depend on where the relevant passage
sits, and the real prompt is read at each of the ``n`` positions. Only model outputs are
stored: the probability of every letter (no top-k cut) and which letters fall inside their
reader's top ``keep_top`` tokens. Rankings and metrics are computed offline by
:mod:`reproduction.experiments.eval_position_test`, so other priors can be tried on the same
runs without the GPU.

Outputs, per dataset: ``results/runs/<experiment>/<model>/<dataset>/<template>/seed<seed>/`` with
``cases.jsonl`` (one row per query: passages used and the prior), ``positions.jsonl`` (one row
per query and position) and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import time
from typing import Any

from reproduction.analysis.position_test import PositionCase, build_cases
from reproduction.config import load_experiment, load_model
from reproduction.data.loaders import load_instances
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
from reproduction.reranking.single_step import (
    SingleStepRanker,
    build_prompt,
    letter_probabilities,
)
from reproduction.reranking.single_step import load_model as load_weights
from reproduction.utils import get_logger, write_json, write_jsonl

log = get_logger(__name__)


def read_letters(
    ranker: SingleStepRanker, prompt: str, n: int, max_length: int, keep_top: int
) -> tuple[dict[int, float], list[int], str]:
    """All letter probabilities, the identifiers inside the top ``keep_top`` tokens, first token."""
    first, probs = ranker.second_token_distribution(prompt, max_length)
    ids = ranker.token_ids(n)
    every = letter_probabilities(probs, ids, None)
    kept = sorted(letter_probabilities(probs, ids, keep_top))
    return every, kept, ranker.tokenizer.decode([first], skip_special_tokens=False)


def read_case(
    ranker: SingleStepRanker,
    case: PositionCase,
    *,
    template: str,
    prompt_format: str,
    placeholder: str,
    max_length: int,
    keep_top: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The case row (with the prior) and one row per position."""
    n, tok = case.n, ranker.tokenizer
    prior_prompt = build_prompt(template, tok, prompt_format, case.query_text, [placeholder] * n)
    prior, _, prior_first = read_letters(ranker, prior_prompt, n, max_length, keep_top)
    case_row = {
        "dataset": case.dataset,
        "query_id": case.query_id,
        "relevant_doc_id": case.relevant.doc_id,
        "relevant_grade": case.grade,
        "negative_doc_ids": [c.doc_id for c in case.negatives],
        "prior": {str(k): v for k, v in prior.items()},
        "prior_first_token": prior_first,
    }
    rows = []
    for position in range(1, n + 1):
        passages = [c.content() for c in case.passages(position)]
        prompt = build_prompt(template, tok, prompt_format, case.query_text, passages)
        real, kept, first = read_letters(ranker, prompt, n, max_length, keep_top)
        rows.append({
            "query_id": case.query_id, "position": position, "first_token": first,
            "real": {str(k): v for k, v in real.items()}, "kept": kept,
        })  # fmt: skip
    return case_row, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="rq6-position")
    parser.add_argument("--model", required=True)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke test: first N cases")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_experiment(args.experiment)
    model_cfg = load_model(args.model)
    rr, test = cfg["reranking"], cfg["test"]
    seed = int(rr["seed"])
    revision = cached_revision(model_cfg["repo_id"])
    if revision != model_cfg["revision"]:
        raise SystemExit(f"cached revision {revision} differs from {model_cfg['revision']}")
    api = load_upstream()  # their seed routine and prompt template
    api.set_seed(seed)
    prompt_format = api.ModelConfig().prompt_format
    experiment_name = cfg["name"] + (f"-limit{args.limit}" if args.limit else "")

    loaded = None
    for dataset in args.datasets or cfg["datasets"]:
        run_dir = run_dir_for(experiment_name, args.model, dataset, rr["template"], seed)
        if (run_dir / "manifest.json").exists() and not args.force:
            log.info("%s already done, skipping", run_dir)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        if not acquire_lock(run_dir):
            log.info("%s is being computed by another job, skipping", run_dir)
            continue
        try:
            instances = load_instances(dataset, depth=int(rr["pool_depth"]))
            cases = build_cases(instances, n=int(test["n"]), min_grade=int(test["min_grade"]))
            log.info("%s: %d of %d queries usable", dataset, len(cases), len(instances))
            cases = cases[: args.limit] if args.limit else cases
            if loaded is None:
                loaded = load_weights(model_cfg["repo_id"])
            model, tokenizer = loaded
            ranker = SingleStepRanker(model, tokenizer, "cuda", int(rr["keep_top"]))
            started = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
            case_rows, position_rows = [], []
            t_start = time.perf_counter()
            for i, case in enumerate(cases, start=1):
                case_row, rows = read_case(
                    ranker, case, template=rr["template"], prompt_format=prompt_format,
                    placeholder=rr["placeholder"], max_length=int(rr["max_length"]),
                    keep_top=int(rr["keep_top"]),
                )  # fmt: skip
                case_rows.append(case_row)
                position_rows.extend(rows)
                elapsed = time.perf_counter() - t_start
                log.info(
                    "[%s/%s] %d/%d queries | %.1f s/query | remaining ~%s",
                    args.model, dataset, i, len(cases), elapsed / i,
                    _fmt(elapsed / i * (len(cases) - i)),
                )  # fmt: skip
            write_jsonl(run_dir / "cases.jsonl", case_rows)
            write_jsonl(run_dir / "positions.jsonl", position_rows)
            write_json(
                run_dir / "manifest.json",
                {
                    "experiment": cfg["name"],
                    "model": {**model_cfg, "cached_revision": revision},
                    "dataset": dataset,
                    "queries_total": len(instances),
                    "queries_used": len(cases),
                    "first_token_not_bracket": sum(
                        1 for r in position_rows if r["first_token"].strip() != "["
                    ),
                    "seconds_total": round(time.perf_counter() - t_start, 1),
                    "started_at": started,
                    "finished_at": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
                    "repo_commit": _repo_commit(),
                    "reranking": rr,
                    "test": test,
                    "hardware": hardware_info(),
                },
            )
        finally:
            release_lock(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
