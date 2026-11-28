"""Hashing and run-id utilities (spec section 9).

Everything that must be reproducible gets a stable hash: raw image bytes,
config dicts, manifests, pair tables. Run ids are derived from content +
timestamp so a rerun with identical inputs is detectable.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(obj: Any) -> Any:
    """Make an object deterministically JSON-serialisable."""
    if isinstance(obj, dict):
        return {k: _canonical(obj[k]) for k in sorted(obj)}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def hash_obj(obj: Any) -> str:
    """Stable hash of an arbitrary (JSON-able) config/manifest object."""
    blob = json.dumps(_canonical(obj), sort_keys=True, separators=(",", ":"))
    return sha256_bytes(blob.encode("utf-8"))


def short(h: str, n: int = 10) -> str:
    return h[:n]


def make_run_id(config_hash: str) -> str:
    """Unique-but-reproducible-ish id: config hash + wall-clock stamp."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return f"run-{stamp}-{short(config_hash, 8)}"
