#!/usr/bin/env python
"""Stage 0 of the family-bias experiment: check every model before any GPU time is spent.

    python scripts/check_family_models.py                # all models of family-bias
    python scripts/check_family_models.py --models gemma-3-4b-it

Runs on a login node (CPU, tokenizers only, no weights loaded). For each model it checks:

1. the Hugging Face cache holds the revision configs/models/<key>.yaml pins (the runner
   refuses to start otherwise);
2. the bracket tokens the decoder feeds (``>``, ``[``, ``]``) exist;
3. the identifier tokens, built by the same code the GPU job runs
   (``ExtendedCapCal.pre_cache_token_ids``), for every variant in the experiment's ``plan``.
   ``authors`` must pass their digit check, and their identifier table, after the
   ``strip_digit_space_token`` fix when the config sets it, must start every digit with the
   digit token itself;
4. the longest prompt of the five DL sets fits in ``max_length`` (longer prompts are cut).

Prints one block per model and exits 1 if anything fails.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from reproduction import paths  # noqa: E402
from reproduction.config import load_experiment, load_model  # noqa: E402
from reproduction.data.loaders import load_instances  # noqa: E402
from reproduction.experiments.run_upstream import cached_revision  # noqa: E402
from reproduction.experiments.upstream import (  # noqa: E402
    build_experiment_config,
    load_upstream,
    strip_digit_space_tokens,
)
from reproduction.reranking.extended import (  # noqa: E402
    format_prompt,
    identifier_labels,
    make_experiment,
)


def _tokenizer(repo_id: str, revision: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        repo_id, revision=revision, use_fast=True, padding_side="left", local_files_only=True
    )


def check_variant(api, exp: dict, model_cfg: dict, variant: str, tokenizer) -> list[str]:
    """Build the GPU job's experiment object around the tokenizer; return its token tables."""
    with tempfile.TemporaryDirectory() as tmp:
        config = build_experiment_config(
            api,
            repo_id=model_cfg["repo_id"],
            reranking=exp["reranking"],
            variant=exp["variants"][variant],
            num_queries=1,
            seed=int(exp["reranking"]["seed"]),
            run_dir=Path(tmp),
        )
        experiment = make_experiment(api, exp["variants"][variant], config)
        experiment.tokenizer, experiment.model, experiment.use_vllm = tokenizer, None, False
        experiment.pre_cache_token_ids()  # raises if the scoring cannot read this tokenizer
        lines = []
        if model_cfg.get("strip_digit_space_token"):
            lines.append(
                f"strip removed the space marker from {strip_digit_space_tokens(experiment)} entries"
            )
        if experiment.spec.id_scoring == "upstream":
            experiment.check_digit_table()  # what the runner checks before decoding
        show = tokenizer.convert_ids_to_tokens
        sample = {i: show(experiment.label_tokens[i]) for i in (1, 9, 10, 20)}
        lines.append(f"label tokens {sample}")
        ids = {
            ">": experiment.gt_id,
            "[ (step 1)": experiment.l_bracket_id,
            "[ (later)": experiment.l_bracket_id_with_special_tokens,
            "]": experiment.r_bracket_id,
        }
        missing = [k for k, v in ids.items() if v is None]
        if missing:
            raise ValueError(f"no token id for {missing}")
        lines.append("brackets " + ", ".join(f"{k}={show([v])[0]}" for k, v in ids.items()))
        return lines


def longest_prompt(api, exp: dict, model_cfg: dict, tokenizer) -> tuple[int, str]:
    rr = exp["reranking"]
    with tempfile.TemporaryDirectory() as tmp:
        config = build_experiment_config(
            api,
            repo_id=model_cfg["repo_id"],
            reranking=rr,
            variant=exp["variants"]["sequence"],
            num_queries=1,
            seed=int(rr["seed"]),
            run_dir=Path(tmp),
        )
    fmt = config.model.prompt_format
    labels = identifier_labels("numeric", int(rr["depth"]))
    worst, where = 0, ""
    for dataset in exp["datasets"]:
        for inst in load_instances(dataset, depth=int(rr["pool_depth"]), top_k=int(rr["depth"])):
            passages = [c.content() for c in inst.candidates]  # as to_base_query passes them
            prompt = format_prompt(fmt, inst.query_text, passages, labels, "numeric")
            n = len(tokenizer(prompt)["input_ids"])
            if n > worst:
                worst, where = n, f"{dataset}/{inst.query_id}"
    return worst, where


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--experiment", default="family-bias")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--skip-prompts", action="store_true", help="skip the prompt-length check")
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HOME", str(paths.hf_home()))
    os.environ["HF_HUB_OFFLINE"] = "1"
    exp = load_experiment(args.experiment)
    plan = exp.get("plan") or {m: list(exp["variants"]) for m in exp["models"]}
    api = load_upstream()
    failures = 0
    for key in args.models or exp["models"]:
        cfg = load_model(key)
        print(f"\n=== {key}  ({cfg['repo_id']})")
        cached = cached_revision(cfg["repo_id"])
        if cached != cfg["revision"]:
            print(f"  FAIL revision: cache has {cached}, config pins {cfg['revision']}")
            print(f"       run: python -m reproduction.data.download models --models {key}")
            failures += 1
            continue
        print(f"  ok   revision {cfg['revision'][:12]} is cached")
        tokenizer = _tokenizer(cfg["repo_id"], cfg["revision"])
        for variant in exp["variants"]:
            planned = variant in plan.get(key, [])
            try:
                lines = check_variant(api, exp, cfg, variant, tokenizer)
            except ValueError as err:
                status = "FAIL" if planned else "n/a "
                failures += planned
                print(f"  {status} {variant}: {err}")
                continue
            print(f"  ok   {variant}{'' if planned else ' (valid, not in the plan)'}")
            for line in lines:
                print(f"         {line}")
        if not args.skip_prompts:
            n, where = longest_prompt(api, exp, cfg, tokenizer)
            limit = int(exp["reranking"]["max_length"])
            status = "ok  " if n <= limit else "FAIL"
            failures += n > limit
            print(f"  {status} longest prompt {n} tokens ({where}), max_length {limit}")
    print(f"\n{'all checks passed' if not failures else f'{failures} check(s) failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
