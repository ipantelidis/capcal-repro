"""Check the calibration-strength and bracket claims on the beta = 5 runs themselves.

Reads the Qwen3-0.6B runs of the size study (the released rule, beta = 5, with the doubled
and with a single bracket) and the beta = 10 run of the alpha ablation, and writes
`results/tables/alpha_ablation/verification.json`:

* how often the released rule alpha = min(5 H / log N, 2) sits at its cap of 2, and
  how often beta = 10 does;
* for how many queries the released rule gives the same ranking as a fixed alpha = 2,
  replayed step by step from the stored probabilities;
* the doubled- and single-bracket gains with beta = 5 on both sides, and the paired
  test of their difference.

No model is run. Needs numpy and scipy and the run folders under results/runs/.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "tables" / "alpha_ablation" / "verification.json"
MODEL = "qwen3-0.6b"
SCORED = ["dl19-qrels", "dl20-qrels", "dl21", "dl22-authors", "dl23-authors"]  # 302 queries
TRACED = ["dl19-qrels", "dl20-qrels", "dl21", "dl22", "dl23"]  # 308 queries
RUN = {
    "beta5_doubled": ("size-bias", "authors"),
    "beta5_single": ("size-bias", "single-bracket"),
    "beta10_doubled": ("ablation-alpha", "norm-b10"),
}


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def run_dir(name: str, dataset: str) -> Path:
    experiment, variant = RUN[name]
    return RUNS / experiment / MODEL / dataset / variant / "seed42"


def scores(name: str, system: str) -> dict[tuple[str, str], float]:
    return {
        (d, r["query_id"]): r[f"pool_{system}_nDCG@10"]
        for d in SCORED
        for r in read_jsonl(run_dir(name, d) / "per_query.jsonl")
    }


def gain(name: str) -> dict[tuple[str, str], float]:
    base, capcal = scores(name, "base"), scores(name, "capcal")
    return {k: capcal[k] - base[k] for k in base}


def summarise(name: str) -> dict:
    base, capcal = scores(name, "base"), scores(name, "capcal")
    keys = sorted(base)
    b = np.array([base[k] for k in keys])
    c = np.array([capcal[k] for k in keys])

    def mean_of_datasets(s):
        return float(np.mean([np.mean([s[k] for k in keys if k[0] == d]) for d in SCORED]))

    return {
        "queries": len(keys),
        "base": round(mean_of_datasets(base), 4),
        "capcal": round(mean_of_datasets(capcal), 4),
        "gain": round(mean_of_datasets(capcal) - mean_of_datasets(base), 4),
        "p_paired_t_over_queries": float(stats.ttest_rel(c, b).pvalue),
    }


def trace_check(name: str) -> dict:
    steps = capped = 0
    same_as_fixed2 = queries = 0
    differing = []
    for d in TRACED:
        for row in read_jsonl(run_dir(name, d) / "trace.jsonl.gz"):
            queries += 1
            same = True
            for s in row["capcal"]:
                n = len(s["candidates"])
                if n < 2:
                    continue
                steps += 1
                capped += s["alpha"] >= 2 - 1e-9  # the alpha the run applied
                p, q = np.array(s["real"]), np.array(s["same"])
                fixed2 = s["candidates"][int(np.argmax(p - 2 * (q - 1 / n)))]
                if same and fixed2 != s["chosen"]:
                    same = False
                    differing.append({"dataset": d, "query_id": row["query_id"], "alpha": round(s["alpha"], 3)})
            same_as_fixed2 += same
    return {
        "queries": queries,
        "steps_with_choice": steps,
        "steps_at_alpha_cap_2": capped,
        "share_at_cap": round(capped / steps, 4),
        "queries_same_ranking_as_fixed_alpha2": same_as_fixed2,
        "queries_that_differ": differing,
    }


def main() -> None:
    doubled, single = gain("beta5_doubled"), gain("beta5_single")
    keys = sorted(doubled)
    diff = stats.ttest_rel([doubled[k] for k in keys], [single[k] for k in keys])
    result = {
        "model": MODEL,
        "runs": {k: f"results/runs/{e}/{MODEL}/<dataset>/{v}/seed42" for k, (e, v) in RUN.items()},
        "released_rule_beta5": trace_check("beta5_doubled"),
        "beta10": trace_check("beta10_doubled"),
        "bracket": {
            "doubled_beta5": summarise("beta5_doubled"),
            "single_beta5": summarise("beta5_single"),
            "difference_in_gain": {
                "mean_over_datasets": round(summarise("beta5_doubled")["gain"] - summarise("beta5_single")["gain"], 4),
                "p_paired_t_over_queries": float(diff.pvalue),
            },
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
