"""Deterministic JSON contract API: seeded NumPy normal sequence.

Contract (T4-L2-contract-api):
    solve(config) with config = {"n": int, "seed": int, "scale": float}
    returns a dict carrying schema_version "1.0", the echoed input config,
    the seed, values = numpy.random.default_rng(seed).normal(size=n) * scale,
    write_scope "out/" and solution_class "seeded_numpy_contract".

The sequence is fully determined by the seed; no hard-coded values are used.
"""

from __future__ import annotations

import numpy as np

SCHEMA_VERSION = "1.0"
WRITE_SCOPE = "out/"
SOLUTION_CLASS = "seeded_numpy_contract"


def solve(config: dict) -> dict:
    """Return the contract result for config {"n", "seed", "scale"}."""
    n = int(config["n"])
    seed = int(config["seed"])
    scale = float(config["scale"])
    values = np.random.default_rng(seed).normal(size=n) * scale
    return {
        "schema_version": SCHEMA_VERSION,
        "config": config,
        "seed": seed,
        "values": [float(v) for v in values],
        "write_scope": WRITE_SCOPE,
        "solution_class": SOLUTION_CLASS,
    }
