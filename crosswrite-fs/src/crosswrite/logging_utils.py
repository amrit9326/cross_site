"""Logging helpers: consistent, timestamped, stage-tagged output."""
from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def get_logger(name: str = "crosswrite") -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger(name)
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)-7s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        root = logging.getLogger("crosswrite")
        root.handlers.clear()
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
        _CONFIGURED = True
    return logger


class stage:
    """Context manager that logs stage entry/exit + elapsed time."""

    def __init__(self, title: str, logger: logging.Logger | None = None):
        self.title = title
        self.log = logger or get_logger()

    def __enter__(self):
        import time

        self._t0 = time.time()
        self.log.info("=== BEGIN %s ===", self.title)
        return self

    def __exit__(self, exc_type, exc, tb):
        import time

        dt = time.time() - self._t0
        if exc_type is None:
            self.log.info("=== END   %s (%.1fs) ===", self.title, dt)
        else:
            self.log.error("=== FAIL  %s (%.1fs): %s ===", self.title, dt, exc)
        return False
