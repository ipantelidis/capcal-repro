"""Project-wide logging configuration.

Call :func:`get_logger` instead of ``logging.getLogger`` so that every module shares
one format and the root handler is configured exactly once. Set ``CAPCAL_LOG_LEVEL``
(e.g. ``DEBUG``) to change verbosity without touching code.
"""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level_name = os.environ.get("CAPCAL_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    root = logging.getLogger("reproduction")
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``reproduction`` namespace."""
    _configure_root()
    if not name.startswith("reproduction"):
        name = f"reproduction.{name}"
    return logging.getLogger(name)
