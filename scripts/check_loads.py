#!/usr/bin/env python3
"""Check that the experiment, upstream code, data, and model load on CPU.

Run from the repository root after sourcing ``environment/activate.sh``::

    python scripts/check_loads.py
    python scripts/check_loads.py --dataset dl21 --model qwen3-0.6b

The model must already be present in the local Hugging Face cache; this script never
downloads files. It loads the model on CPU and runs a tiny forward pass, not a reranking.
"""

from __future__ import annotations

import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from reproduction.config import load_experiment, load_model
from reproduction.data.loaders import load_instances
from reproduction.experiments.upstream import load_upstream


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="table1", help="experiment config name")
    parser.add_argument("--model", default="qwen3-0.6b", help="model config name")
    parser.add_argument(
        "--dataset", default="dl19-qrels", help="dataset key (defaults to the tagged Slurm job)"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="CPU threads for the model check (default: at most 4)",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    torch.set_num_threads(args.threads)

    experiment_cfg = load_experiment(args.experiment)
    model_cfg = load_model(args.model)
    print(f"[OK] loaded configs: {args.experiment}, {args.model}", flush=True)

    load_upstream()
    print("[OK] imported authors' upstream code", flush=True)

    reranking = experiment_cfg["reranking"]
    instances = load_instances(
        args.dataset,
        depth=int(reranking["pool_depth"]),
        top_k=int(reranking["depth"]),
    )
    if not instances:
        raise RuntimeError(f"dataset {args.dataset!r} loaded no ranking instances")
    first = instances[0]
    if not first.query_text or not first.candidates:
        raise RuntimeError(f"dataset {args.dataset!r} has an empty query or candidate list")
    print(
        f"[OK] loaded dataset {args.dataset}: {len(instances)} queries, "
        f"{len(first.candidates)} candidates in first query",
        flush=True,
    )

    repo_id = model_cfg["repo_id"]
    revision = model_cfg["revision"]
    tokenizer = AutoTokenizer.from_pretrained(
        repo_id, revision=revision, local_files_only=True
    )
    inputs = tokenizer("CPU smoke test", return_tensors="pt")
    if inputs["input_ids"].numel() == 0:
        raise RuntimeError("tokenizer returned no input tokens")
    print(f"[OK] loaded tokenizer: {repo_id} @ {revision}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        local_files_only=True,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float32,
    ).to("cpu")
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count == 0:
        raise RuntimeError("loaded model has no parameters")
    with torch.inference_mode():
        output = model(**inputs)
    if output.logits.shape[:2] != inputs["input_ids"].shape:
        raise RuntimeError(f"unexpected model output shape: {tuple(output.logits.shape)}")
    print(
        f"[OK] loaded model on CPU ({parameter_count:,} parameters); "
        f"forward pass logits shape={tuple(output.logits.shape)}",
        flush=True,
    )
    print("All load checks passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
