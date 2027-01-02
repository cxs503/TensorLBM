#!/usr/bin/env python3
"""Node import shim for X384 jobs: stub ``einops`` when the node image lacks it.

Some cluster node images (e.g. the x86_64 node) do not ship ``einops``.  The
``tensorlbm.ai`` package init imports it at module level (via the ai.nn
attention modules), which breaks ``import tensorlbm.suboff_ad`` on such nodes
even though the SUBOFF soft-geometry GEMM path never calls einops at runtime
(the attention/encoder/decoder modules are not instantiated by this
experiment).  This shim installs minimal import-time stubs only when the real
package is absent; any runtime call into the stub fails loudly.
"""

from __future__ import annotations

import sys
import types


def _install() -> None:
    try:
        import einops  # noqa: F401
        import einops.layers.torch  # noqa: F401

        return
    except ImportError:
        pass

    def _missing(*a, **k):
        raise RuntimeError("einops stub called at runtime; package not on this node")

    einops = types.ModuleType("einops")
    einops.rearrange = _missing
    einops.repeat = _missing
    layers = types.ModuleType("einops.layers")
    torch_mod = types.ModuleType("einops.layers.torch")

    class Rearrange:  # minimal placeholder, never instantiated on this path
        def __init__(self, *a, **k):
            raise RuntimeError("einops.layers.torch.Rearrange stub instantiated")

    torch_mod.Rearrange = Rearrange
    layers.torch = torch_mod
    einops.layers = layers
    sys.modules["einops"] = einops
    sys.modules["einops.layers"] = layers
    sys.modules["einops.layers.torch"] = torch_mod


_install()
