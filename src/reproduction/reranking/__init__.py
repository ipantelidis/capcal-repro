"""Listwise reranking: prompts, identifier scoring, calibration and constrained decoding.

Implemented:

- ``extended.py``     ExtendedCapCal, a subclass of the authors' adaptive class with
                      configurable placeholders, identifiers, identifier scoring, alpha
                      schedule and "[[" context, plus per-step traces (Tables 3, 4, RQ2, RQ3).

Planned contents:

- ``prompt.py``       RankGPT/RankLLM prompt template; chat-template vs. literal-tag
                      rendering; identifier formats; placeholder prompt construction.
- ``scoring.py``      identifier-level probabilities P(d_i | x, t_<k) (paper Eq. 2) with
                      explicit options for the termination term and the conditioning context.
- ``calibration.py``  score rules: none (baseline), fixed α, adaptive α (paper β·H and
                      the upstream min(5H/log N, 2) variant), applied in probability space.
- ``decoder.py``      constrained greedy decoding over the remaining candidates, two KV
                      caches (real and placeholder prompt), per-step diagnostics.
- ``baselines.py``    free-generation baseline, permutation self-consistency (PSC).
"""
