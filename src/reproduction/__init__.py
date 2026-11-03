"""reproduction: reproducibility study and extensions of CapCal.

CapCal (Lv, Gu et al., ACL 2026) is a training-free method that removes position
bias from generative listwise rerankers by subtracting a content-agnostic prior,
estimated with placeholder passages, from the identifier probabilities during
constrained decoding.

Package layout (see docs/DESIGN.md for the rationale):

- :mod:`reproduction.paths`       resolves data / results / cache locations
- :mod:`reproduction.data`        dataset registry, downloads, loaders, common schema
- :mod:`reproduction.models`      model loading and tokenizer utilities
- :mod:`reproduction.reranking`   prompts, identifier scoring, calibration, decoding
- :mod:`reproduction.evaluation`  metrics, significance tests, position-bias diagnostics
- :mod:`reproduction.experiments` command-line entry points that tie everything together
"""

__version__ = "0.1.0"
