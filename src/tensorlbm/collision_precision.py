"""Experimental CPU D3Q19 BGK mixed precision; not a certified solver path.

Compute the existing unforced BGK in FP64, store FP32. Optionally choose
one or two adjacent representable populations per cell to reduce the
mass/momentum residual relative to the input, never worsening a component.
This is local rounding control, not a guarantee of global AMR conservation.
"""
import math

import torch

from .d3q19 import C
from .solver3d import collide_bgk3d


def _round_four_moments(
    original: torch.Tensor, ideal: torch.Tensor, *, consensus: bool = False, cost_tiebreak: bool = False
) -> torch.Tensor:
    rounded = ideal.float()
    basis = torch.cat((torch.ones((1, 19), dtype=torch.float64), C.T.double()))
    residual = basis @ (original - rounded.double())
    toward = torch.where(ideal > rounded.double(), float("inf"), -float("inf"))
    adjacent = torch.nextafter(rounded, toward.float())
    eligible = (
        (ideal != rounded.double())
        & torch.isfinite(adjacent)
        & (adjacent >= 0)
        & ((adjacent.double() - ideal) * (ideal - rounded.double()) >= 0)
    )
    delta = torch.where(eligible, adjacent.double() - rounded.double(), 0.0)
    # Dummy direction permits single flips; distinct pairs permit two.
    n = rounded.shape[1]
    changes = torch.cat(
        (torch.zeros((1, 4, n), dtype=torch.float64),
         delta[:, None, :] * basis.T[:, :, None]),
        dim=0,
    )
    valid = torch.cat((torch.ones((1, n), dtype=torch.bool), eligible))
    pairs = torch.triu_indices(20, 20, offset=1)
    i, j = pairs
    trials = residual[None, :, :] - changes[i] - changes[j]
    score = trials.abs().sum(dim=1)
    feasible = (
        valid[i] & valid[j]
        & (trials.abs() <= residual.abs()[None, :, :]).all(dim=1)
        & (score < residual.abs().sum(dim=0)[None, :])
    )
    ranked = torch.where(feasible, score, float("inf"))
    best = ranked.argmin(dim=0)
    if consensus:
        # Only directions shared by every equally optimal feasible pair are
        # eligible. A common singleton is still rechecked on stored values.
        # This removes the index-order tie break without a larger pair search.
        best_score = ranked.gather(0, best[None, :])
        winners = feasible & (ranked == best_score)
        if cost_tiebreak:
            # Among equally good conserved-moment candidates prefer the
            # smallest additional squared population error (per local ULP).
            # Exact cost ties still use consensus, never direction order.
            ulp = delta.abs().clamp_min(torch.finfo(torch.float64).tiny)
            fraction = (ideal - rounded.double()).abs() / ulp
            cost = torch.cat((torch.zeros((1, n), dtype=torch.float64),
                              torch.where(eligible, 1 - 2 * fraction, 0.0)))
            pair_cost = cost[i] + cost[j]
            ranked_cost = torch.where(winners, pair_cost, float("inf"))
            best = ranked_cost.argmin(dim=0)
            winners = winners & (ranked_cost == ranked_cost.gather(0, best[None, :]))
    active = feasible.any(dim=0)
    columns = torch.arange(n)[active]
    updated = rounded.clone()
    for indices in (i, j):
        selected = indices[best]
        if consensus:
            contains = (i[:, None] == selected[None, :]) | (j[:, None] == selected[None, :])
            shared = ((~winners) | contains).all(dim=0)[active]
        directions = selected[active] - 1
        real = directions >= 0
        if consensus:
            real = real & shared
        d, c = directions[real], columns[real]
        updated[d, c] = adjacent[d, c]
    # Re-evaluate actual stored values, rather than trusting candidate arithmetic.
    final = basis @ (original - updated.double())
    accept = (
        (final.abs() <= residual.abs()).all(dim=0)
        & (final.abs().sum(dim=0) < residual.abs().sum(dim=0))
    )
    return torch.where(accept[None, :], updated, rounded)


def collide_bgk3d_mixed(
    f: torch.Tensor,
    tau: float,
    *,
    policy: str = "fp64_nearest",
    chunk_cells: int = 512,
) -> torch.Tensor:
    """Opt-in FP32 CPU state, FP64 BGK; no AD, forcing or negative states.

    The default mixed policy is ordinary nearest rounding. The four_moment
    candidate is bounded to adjacent FP32 values. The four_moment_consensus
    variant retains only moves shared by every equally optimal pair, removing
    direction-index tie selection for the same input. The experimental
    four_moment_consensus_cost breaks moment-score ties by normalized squared
    rounding error before taking the same consensus. No clipping, density
    rescaling or global residual redistribution. Existing BGK remains unchanged.
    """
    if policy not in ("fp64_nearest", "four_moment", "four_moment_consensus", "four_moment_consensus_cost"):
        raise ValueError("unknown mixed collision policy")
    if f.device.type != "cpu" or f.dtype != torch.float32 or f.requires_grad:
        raise ValueError("mixed collision requires an FP32 CPU state without AD")
    if f.ndim != 4 or f.shape[0] != 19 or f.numel() == 0:
        raise ValueError("expected nonempty (19, nz, ny, nx) state")
    if not math.isfinite(tau) or tau <= 0.5:
        raise ValueError("tau must be finite and greater than 0.5")
    if not isinstance(chunk_cells, int) or chunk_cells < 1:
        raise ValueError("chunk_cells must be positive")
    flat = f.reshape(19, -1)
    out = torch.empty_like(flat)
    for start in range(0, flat.shape[1], chunk_cells):
        original = flat[:, start:start + chunk_cells].double()
        if (not torch.isfinite(original).all() or (original < 0).any()
                or (original.sum(dim=0) <= 1e-12).any()):
            raise ValueError("requires finite nonnegative populations and positive density")
        ideal = collide_bgk3d(original.reshape(19, 1, 1, -1), tau).reshape_as(original)
        if not torch.isfinite(ideal).all() or (ideal < 0).any():
            raise FloatingPointError("invalid FP64 collision populations")
        if not torch.isfinite(ideal.float()).all():
            raise FloatingPointError("FP32 collision overflow")
        out[:, start:start + chunk_cells] = (
            _round_four_moments(
                original, ideal, consensus=policy.startswith("four_moment_consensus"),
                cost_tiebreak=policy == "four_moment_consensus_cost",
            )
            if policy != "fp64_nearest" else ideal.float()
        )
    return out.reshape_as(f)
