"""Streaming must stay a cheap permutation under autograd.

Filling a fresh buffer with ``out[q] = ...`` turns every assignment into a ``CopySlices`` node whose
backward clones the whole ``(Q, nz, ny, nx)`` gradient; a D3Q19 step then pays 19 (roll) to 61
(slice pieces) full-gradient clones for the streaming alone.  The functional streaming functions do
the permutation as one pass of slice copies forward and one pass of the inverse copies backward:
bit-identical forward and gradient, nothing saved, nothing cloned.  The legacy in-place forms are
kept here as the reference.
"""

from __future__ import annotations

import os

import pytest
import torch

from tensorlbm import diff3d
from tensorlbm._lattice3d_primitives import roll_stream_3d, stream_permute
from tensorlbm.gemm_step import SHIFTS as GEMM_SHIFTS
from tensorlbm.gemm_step import stream_ as gemm_stream
from tensorlbm.gemm_step import stream_into
from tensorlbm.solver3d import _D3Q19_SHIFTS, _rollcat, stream3d, stream3d_cat, stream3d_roll

# TENSORLBM_TEST_DEVICE overrides the default (CUDA when present, else the CPU), e.g. "sdaa".
DEVICE = torch.device(
    os.environ.get("TENSORLBM_TEST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
)
SHAPE = (19, 6, 5, 8)


def legacy_roll_stream(f: torch.Tensor, shifts) -> torch.Tensor:
    out = torch.empty_like(f)
    for q, (sx, sy, sz) in enumerate(shifts):
        out[q] = (
            f[q]
            if (sx, sy, sz) == (0, 0, 0)
            else torch.roll(f[q], shifts=(sz, sy, sx), dims=(0, 1, 2))
        )
    return out


def legacy_cat_stream(f: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(f)
    out[0].copy_(f[0])
    for q in range(1, f.shape[0]):
        sx, sy, sz = _D3Q19_SHIFTS[q]
        d = f[q]
        if sz:
            d = _rollcat(d, sz, 0)
        if sy:
            d = _rollcat(d, sy, 1)
        if sx:
            d = _rollcat(d, sx, 2)
        out[q] = d
    return out


def legacy_diff3d_stream(f: torch.Tensor, c) -> torch.Tensor:
    out = torch.empty_like(f)
    out[0] = f[0]
    for i in range(1, f.shape[0]):
        cx, cy, cz = int(c[i, 0]), int(c[i, 1]), int(c[i, 2])
        out[i] = torch.roll(f[i], shifts=(-cz, -cy, -cx), dims=(0, 1, 2))
    return out


def legacy_gemm_stream(fp: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(fp)
    stream_into(out, fp, dirs=range(19))
    return out


def legacy_roll_stack(f: torch.Tensor, shifts) -> torch.Tensor:
    return torch.stack(
        [
            f[q] if not any(shifts[q]) else torch.roll(f[q], shifts[q], (0, 1, 2))
            for q in range(f.shape[0])
        ],
        dim=0,
    )


def graph_nodes(out: torch.Tensor) -> list:
    seen, nodes, stack = {}, [], [out.grad_fn]
    while stack:
        n = stack.pop()
        if n is None or id(n) in seen:
            continue
        seen[id(n)] = n
        nodes.append(n)
        stack.extend(f for f, _ in n.next_functions if f is not None)
    return nodes


def forward_backward(fn, f: torch.Tensor, g: torch.Tensor):
    x = f.clone().requires_grad_(True)
    out = fn(x)
    (out * g).sum().backward()
    return out.detach(), x.grad, graph_nodes(out)


def assert_matches_legacy(name, fn, legacy, f, g):
    y, gx, nodes = forward_backward(fn, f, g)
    y_ref, gx_ref, _ = forward_backward(legacy, f, g)
    assert torch.equal(y, y_ref), name
    assert torch.equal(gx, gx_ref), name
    clones = [
        type(n).__name__ for n in nodes if type(n).__name__ in ("CopySlices", "CloneBackward0")
    ]
    assert not clones, (name, clones[:5])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_streaming_functions_match_the_legacy_in_place_forms(dtype, monkeypatch) -> None:
    gen = torch.Generator().manual_seed(3)
    f = torch.rand(SHAPE, generator=gen, dtype=dtype).to(DEVICE)
    g = torch.rand(SHAPE, generator=gen, dtype=dtype).to(DEVICE)
    c, _ = diff3d.constants(device=DEVICE, dtype=dtype)
    d3q19 = _D3Q19_SHIFTS
    cases = [
        ("gemm_step.stream_", gemm_stream, legacy_gemm_stream),
        (
            "stream_permute",
            lambda x: stream_permute(x, GEMM_SHIFTS),
            lambda x: legacy_roll_stream(x, d3q19),
        ),
        (
            "roll_stream_3d",
            lambda x: roll_stream_3d(x, d3q19),
            lambda x: legacy_roll_stream(x, d3q19),
        ),
        ("solver3d.stream3d_roll", stream3d_roll, lambda x: legacy_roll_stream(x, d3q19)),
        ("solver3d.stream3d_cat", stream3d_cat, legacy_cat_stream),
        ("diff3d.stream3d", lambda x: diff3d.stream3d(x, c), lambda x: legacy_diff3d_stream(x, c)),
    ]
    for mode, legacy in (
        ("cat", legacy_cat_stream),
        ("roll", lambda x: legacy_roll_stream(x, d3q19)),
    ):
        monkeypatch.setenv("TL_STREAM_MODE", mode)
        cases.append((f"solver3d.stream3d[{mode}]", stream3d, legacy))
    for name, fn, legacy in cases:
        assert_matches_legacy(name, fn, legacy, f, g)


def test_stream_permute_matches_torch_roll_for_every_shift_sign() -> None:
    shifts = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    gen = torch.Generator().manual_seed(11)
    f = torch.rand((27, 5, 7, 6), generator=gen, dtype=torch.float64).to(DEVICE)
    g = torch.rand(f.shape, generator=gen, dtype=torch.float64).to(DEVICE)
    assert_matches_legacy(
        "27 shifts",
        lambda x: stream_permute(x, shifts),
        lambda x: legacy_roll_stack(x, shifts),
        f,
        g,
    )


def test_stream_permute_passes_gradcheck_and_double_backward() -> None:
    gen = torch.Generator().manual_seed(13)
    f = torch.rand(SHAPE, generator=gen, dtype=torch.float64).to(DEVICE)
    x = f.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda t: stream_permute(t, GEMM_SHIFTS), (x,))

    def second_order(fn):
        x = f.clone().requires_grad_(True)
        w = torch.rand(f.shape, generator=gen, dtype=torch.float64).to(DEVICE).requires_grad_(True)
        gx, _ = torch.autograd.grad((fn(x) * w).sum(), (x, w), create_graph=True)
        (g2,) = torch.autograd.grad((gx * f).sum(), (w,))
        return g2

    assert torch.equal(
        second_order(lambda t: stream_permute(t, GEMM_SHIFTS)),
        second_order(lambda t: legacy_roll_stack(t, GEMM_SHIFTS)),
    )


def test_gemm_stream_gradient_is_the_inverse_permutation() -> None:
    f = torch.rand(SHAPE, generator=torch.Generator().manual_seed(5), dtype=torch.float64).to(
        DEVICE
    )
    g = torch.rand(SHAPE, generator=torch.Generator().manual_seed(6), dtype=torch.float64).to(
        DEVICE
    )
    x = f.clone().requires_grad_(True)
    (gemm_stream(x) * g).sum().backward()
    expected = torch.stack(
        [torch.roll(g[q], tuple(-s for s in GEMM_SHIFTS[q]), (0, 1, 2)) for q in range(19)]
    )
    assert torch.equal(x.grad, expected)
