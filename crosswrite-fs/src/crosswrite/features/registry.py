"""Feature registry (spec Stage 5): every feature declares a metadata contract
(name, family, version, evidence levels, range, required view, missing policy,
invariance class). This makes the bank auditable and drives the metamorphic
tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


# invariance classes used by metamorphic tests
INVARIANT = "invariant"        # should not change under the transform
MILD = "mild"                  # should change only mildly
STRONG = "strong"              # expected to change strongly


@dataclass
class FeatureSpec:
    name: str
    family: str
    version: str = "1"
    evidence_levels: tuple = ("page", "paragraph", "line")
    vmin: float = -np.inf
    vmax: float = np.inf
    view: str = "style"        # which preprocessing view it needs
    missing_policy: str = "nan"  # how to represent a missing value
    # declared behavior under transforms -> for metamorphic tests
    invariance: dict = field(default_factory=lambda: {
        "translate": INVARIANT, "scale": MILD, "rotate_small": MILD,
        "contrast": MILD, "compress": MILD,
    })
    cost: str = "low"


class FeatureRegistry:
    def __init__(self):
        self._specs: dict[str, FeatureSpec] = {}

    def register(self, spec: FeatureSpec):
        if spec.name in self._specs:
            raise ValueError(f"Duplicate feature '{spec.name}'")
        self._specs[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._specs)

    def spec(self, name: str) -> FeatureSpec:
        return self._specs[name]

    def families(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for n, s in self._specs.items():
            out.setdefault(s.family, []).append(n)
        return out


REGISTRY = FeatureRegistry()
