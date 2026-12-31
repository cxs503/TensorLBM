#!/usr/bin/env python3
"""X304 tests: torch.save heap-corruption probe (audit of SP1-D1).

Container-runnable (no solver step, no remote).  Verifies:
* the probe script is importable and its digest helper is correct;
* atomic_torch_save round-trips a population-scale fp64 tensor with a
  matching digest (the same write path the production runner uses);
* the probe's exit contract (ok flag) is consistent with the digests.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.checkpoint_io import atomic_torch_save  # noqa: E402


def _digest(t: torch.Tensor) -> str:
    import hashlib

    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def test_digest_helper_deterministic() -> None:
    a = torch.randn(19, 8, 8, 8, dtype=torch.float64)
    assert _digest(a) == _digest(a.clone())
    b = a.clone()
    b[0, 0, 0, 0] += 1.0
    assert _digest(a) != _digest(b)


def test_atomic_torch_save_roundtrip_population_scale() -> None:
    # L=20 D3Q19 scale (small enough for the container): 19 x 20^3 fp64.
    pop = torch.randn(19, 20, 20, 20, dtype=torch.float64)
    hist = torch.randn(50, dtype=torch.float64)
    d0 = _digest(pop)
    with tempfile.TemporaryDirectory() as td:
        p = atomic_torch_save({"populations": pop, "friction_history": hist}, Path(td) / "c.pt")
        st = torch.load(p, map_location="cpu", weights_only=True)
        assert _digest(st["populations"]) == d0
        assert torch.equal(st["friction_history"], hist)


def test_probe_module_imports_and_contract() -> None:
    # The probe must be importable (no side effects at import time) and its
    # main() must return 0 on a clean run with a small L.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "x304_probe", Path(__file__).resolve().parent / "x304_torchsave_probe.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory() as td:
        import os

        old = os.environ.get("X304_OUT")
        os.environ["X304_OUT"] = str(Path(td) / "probe.json")
        os.environ["X304_L"] = "12"
        try:
            rc = mod.main()
        finally:
            if old is None:
                os.environ.pop("X304_OUT", None)
            else:
                os.environ["X304_OUT"] = old
            os.environ.pop("X304_L", None)
        assert rc == 0
        info = json.loads((Path(td) / "probe.json").read_text())
        assert info["ok"] is True
        assert info["digest_match_1"] is True
        assert info["digest_match_2"] is True


if __name__ == "__main__":
    test_digest_helper_deterministic()
    test_atomic_torch_save_roundtrip_population_scale()
    test_probe_module_imports_and_contract()
    print("x304 tests: 3 passed")
