"""Deterministic seeding for Python, NumPy and PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, *, deterministic_torch: bool = True) -> None:
    """Seed every RNG we use.

    ``deterministic_torch`` additionally asks PyTorch to use deterministic kernels where
    available. Greedy constrained decoding is deterministic anyway, but this keeps any
    sampling-based baseline (e.g. permutation self-consistency shuffles) reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
