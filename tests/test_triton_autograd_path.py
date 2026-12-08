"""The production-order differentiable step on Triton kernels: adjoint pair.

:mod:`tensorlbm.triton_autograd_path` moves the collision and the streaming of
:func:`tensorlbm.autograd_path.differentiable_step` onto Triton kernels and
keeps every boundary closure eager.  The eager step is the audited reference:
``tests/test_autograd_path.py`` checks its forward and, in float64, its autograd
adjoint against finite differences.  The kernels are fp32-only, so this file
ties their adjoint to that reference in float32:

* forward: the kernel step equals the eager step over every closure and the
  three solid modes (no solid / hard mask / soft geometry);
* the kernel adjoints on their own: the collision adjoint against autograd of
  :func:`tensorlbm.solver3d.collide_bgk3d`; the stream adjoint is a permutation
  of the upstream gradient and equals the eager one bit for bit;
* the whole step: the kernel adjoint against the eager autograd adjoint and
  against the float64 eager adjoint, for the state, ``tau``, the inlet and
  outlet variables, the wall variable, the previous outlet face and the shape
  parameter;
* the kernel adjoint against a finite difference of the kernel's own forward,
  on the drag of a rollout;
* the three-step rollout with the convective outlet, forward and adjoint;
* the hard limit: at ``epsilon = 1/64`` the soft chain is the hard chain.

A kernel reduces in another order than eager code, so adjoints are compared
relative to their largest component at ``1e-4``, and eager float32 is held to
the same distance from the float64 reference.

No CUDA device was reachable where this file was written.  With
``TRITON_INTERPRET=1`` the same kernel source runs through Triton's interpreter
on CPU and the file runs there, exactly like ``tests/test_triton_fused_diff.py``;
``tl.dot`` has no float64, so the adjoint kernel cannot be run in float64
either.  Compiled-GPU parity of these numbers is still to be recorded.
"""

from __future__ import annotations

import os

import pytest
import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
    rollout,
)
from tensorlbm.boundaries3d import sphere_mask
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.soft_geometry import SampledGeometry, SoftGeometry
from tensorlbm.solver3d import collide_bgk3d, stream3d
from tensorlbm.triton_autograd_path import (
    DEFAULT_BLOCK,
    _launch_collide_adjoint,
    _TritonStream,
    interpreter_mode,
    is_available,
    triton_differentiable_step,
    triton_rollout,
)

pytestmark = pytest.mark.skipif(
    not is_available(), reason="needs CUDA for compiled Triton kernels or TRITON_INTERPRET=1"
)

NZ, NY, NX = 6, 8, 12
SHAPE = (19, NZ, NY, NX)
CENTRE = (7.0, 4.0, 3.0)  # (cx, cy, cz)
RADIUS = 2.0
U_IN = 0.08
TAU = 0.8
CPU = torch.device("cpu")
INLET = InletSpec(ux=U_IN, method="zouhe")
OUTLET = OutletSpec(method="convective")
# fp32: a kernel and eager code agree to rounding
FORWARD_TOL, KERNEL_TOL = 1e-6, 1e-5
# fp32 adjoints of a whole step, boundary closures included, reduce in different orders
ADJOINT_TOL = 1e-4
# a float32 finite difference sits on its rounding floor near a relative step of 1e-2
FD_TOL, FD_STEPS = 1e-3, (1e-1, 3e-2, 1e-2)
SOLIDS = ("no solid", "hard mask", "soft sphere")
WEIGHTS = torch.rand(SHAPE, generator=torch.Generator().manual_seed(5), dtype=torch.float64) - 0.5

CLOSURES = {
    "periodic": {},
    "zouhe + convective": {"inlet": INLET, "outlet": OUTLET},
    "equilibrium + copy": {
        "inlet": InletSpec(ux=U_IN, method="equilibrium"),
        "outlet": OutletSpec(method="copy"),
    },
    "freestream walls": {"walls": WallSpec(method="freestream", ux=U_IN)},
    "per-face walls": {
        "inlet": INLET,
        "outlet": OUTLET,
        "walls": WallSpec(
            method="free-slip",
            overrides={
                "-y": WallSpec(method="free-slip"),
                "+z": WallSpec(method="freestream", ux=U_IN),
            },
        ),
    },
}


def _field(seed: int = 0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Rest state at ``U_IN`` plus noise: nothing is symmetric by accident."""
    ones = torch.ones(NZ, NY, NX, dtype=torch.float64)
    zeros = torch.zeros_like(ones)
    noise = torch.rand(SHAPE, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return (equilibrium3d(ones, U_IN * ones, zeros, zeros) + 0.02 * (noise - 0.5)).to(dtype)


def _soft(radius: float | torch.Tensor = RADIUS) -> SoftGeometry:
    return SoftGeometry(center=CENTRE, size=(radius,), epsilon=0.3)


def solid_kwargs(solid: str) -> dict:
    """The solid mode as keyword arguments of the step."""
    if solid == "hard mask":
        return {
            "mask": sphere_mask(
                NX, NY, NZ, cx=CENTRE[0], cy=CENTRE[1], cz=CENTRE[2], radius=RADIUS, device=CPU
            )
        }
    if solid == "soft sphere":
        return {"soft": _soft()}
    return {}


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    """``|a - b|`` relative to the largest component of either."""
    return float((a - b).abs().max() / torch.clamp(a.abs().max(), min=b.abs().max()))


def test_interpreter_flag_reported() -> None:
    assert interpreter_mode() == (os.environ.get("TRITON_INTERPRET", "0") == "1")
    assert is_available() == (torch.cuda.is_available() or interpreter_mode())


@pytest.mark.parametrize("solid", SOLIDS)
@pytest.mark.parametrize("closure", CLOSURES)
def test_forward_matches_the_eager_step(closure: str, solid: str) -> None:
    x = _field()
    kwargs = CLOSURES[closure] | solid_kwargs(solid)
    eager = differentiable_step(x, TAU, return_probe=True, **kwargs)
    kernel = triton_differentiable_step(x, TAU, return_probe=True, **kwargs)
    for mine, theirs in zip(kernel, eager, strict=True):
        torch.testing.assert_close(mine, theirs, rtol=FORWARD_TOL, atol=1e-8)


def test_kernel_adjoins_match_the_eager_ones() -> None:
    """Collision adjoint against autograd of the eager collision; stream adjoint exactly."""
    f = _field().requires_grad_(True)
    upstream = torch.rand(SHAPE, generator=torch.Generator().manual_seed(3)) - 0.5
    tau = torch.tensor(TAU, requires_grad=True)
    value = (collide_bgk3d(f, tau) * upstream).sum()
    df_eager, dtau_eager = torch.autograd.grad(value, [f, tau])
    df_kernel, dtau_kernel = _launch_collide_adjoint(f.detach(), upstream, TAU, DEFAULT_BLOCK)
    assert _relative(df_kernel, df_eager) < KERNEL_TOL
    assert _relative(dtau_kernel, dtau_eager) < KERNEL_TOL

    (stream_kernel,) = torch.autograd.grad(
        (_TritonStream.apply(f, DEFAULT_BLOCK) * upstream).sum(), f
    )
    (stream_eager,) = torch.autograd.grad((stream3d(f) * upstream).sum(), f)
    assert torch.equal(stream_kernel, stream_eager)
    assert not torch.equal(stream_eager, upstream)


class _Leaves:
    """Leaf variables of the most complete closure: every argument carries a gradient."""

    def __init__(self, solid: str, dtype: torch.dtype) -> None:
        def leaf(value: float) -> torch.Tensor:
            return torch.tensor(value, dtype=dtype, requires_grad=True)

        self.solid, self.dtype = solid, dtype
        self.f0 = _field(dtype=dtype).requires_grad_(True)
        self.tau = leaf(TAU)
        self.ux, self.uy, self.uz = leaf(U_IN), leaf(0.004), leaf(-0.003)
        self.u_conv = leaf(0.06)
        self.wall_ux = leaf(0.05)
        self.outlet_prev = (_field(seed=1, dtype=dtype)[..., -1:] * 0.9).requires_grad_(True)
        self.radius = leaf(RADIUS) if solid == "soft sphere" else None
        self.names = ["f0", "tau", "ux", "uy", "uz", "u_conv", "wall_ux", "outlet_prev"]
        if self.radius is not None:
            self.names.append("radius")

    def run(self, step) -> torch.Tensor:
        """A scalar objective that touches both outputs of the step."""
        soft = None if self.radius is None else _soft(self.radius)
        f_new, probe = step(
            self.f0,
            self.tau,
            solid_kwargs(self.solid).get("mask"),
            return_probe=True,
            inlet=InletSpec(ux=self.ux, uy=self.uy, uz=self.uz, method="zouhe"),
            outlet=OutletSpec(method="convective", u_conv=self.u_conv),
            walls=WallSpec(
                method="free-slip", overrides={"+z": WallSpec(method="freestream", ux=self.wall_ux)}
            ),
            outlet_prev=self.outlet_prev,
            soft=soft,
        )
        weights = WEIGHTS.to(self.dtype)
        return (f_new * weights).sum() + (probe * weights.flip(0)).sum()

    def gradient(self, step) -> dict[str, torch.Tensor]:
        gradients = torch.autograd.grad(self.run(step), [getattr(self, n) for n in self.names])
        return dict(zip(self.names, gradients, strict=True))


@pytest.mark.parametrize("solid", ["hard mask", "soft sphere"])
def test_adjoint_matches_the_eager_autograd(solid: str) -> None:
    kernel = _Leaves(solid, torch.float32).gradient(triton_differentiable_step)
    eager = _Leaves(solid, torch.float32).gradient(differentiable_step)
    reference = _Leaves(solid, torch.float64).gradient(differentiable_step)
    for name, exact in reference.items():
        exact = exact.float()
        to_kernel = _relative(kernel[name], exact)
        to_eager = _relative(eager[name], exact)
        between = _relative(kernel[name], eager[name])
        print(
            f"{solid} dL/d{name}: kernel vs float64 {to_kernel:.2e}, "
            f"eager vs float64 {to_eager:.2e}, kernel vs eager {between:.2e}"
        )
        assert max(to_kernel, to_eager, between) < ADJOINT_TOL, name


def test_adjoint_matches_a_difference_of_the_kernel_forward() -> None:
    """Drag gradients from the adjoint against central differences of the kernel forward."""
    mask = solid_kwargs("hard mask")["mask"]
    # The nearest solid cells are five cells downstream of the inlet and three cells
    # upstream of it round the periodic box: the drag does not see the inlet until the
    # fourth step (measured: exactly 0 before, 0.1875 at four steps); six steps take
    # both paths.
    cases = (("tau", TAU, 2), ("inlet ux", U_IN, 6), ("radius", RADIUS, 2))

    def drag(name: str, value: float | torch.Tensor, steps: int) -> torch.Tensor:
        soft = _soft(value) if name == "radius" else None
        probes = triton_rollout(
            _field(),
            steps,
            value if name == "tau" else TAU,
            None if soft is not None else mask,
            soft=soft,
            inlet=InletSpec(ux=value if name == "inlet ux" else U_IN, method="zouhe"),
            return_probes=True,
        )[1]
        weight = mask if soft is None else soft.solid_weight(NZ, NY, NX, dtype=torch.float32)
        return sum(obstacle_force(probe, weight)[0] for probe in probes)

    for name, base, steps in cases:
        value = torch.tensor(base, requires_grad=True)
        (ad,) = torch.autograd.grad(drag(name, value, steps), value)
        ad = float(ad)
        assert ad != 0.0, name
        sweep = {}
        for step in FD_STEPS:
            half = step * base
            plus = float(drag(name, base + half, steps))
            minus = float(drag(name, base - half, steps))
            fd = (plus - minus) / (2.0 * half)
            sweep[step] = abs(fd - ad) / max(abs(fd), abs(ad))
        print(f"d(drag)/d({name}): adjoint {ad:+.6e}, relative error by step {sweep}")
        assert min(sweep.values()) < FD_TOL, name


def test_rollout_matches_the_eager_rollout() -> None:
    """Three steps with the convective outlet recursing on its own previous face."""
    results = {}
    for name, function in (("eager", rollout), ("kernel", triton_rollout)):
        f0 = _field().requires_grad_(True)
        u_conv = torch.tensor(0.06, requires_grad=True)
        f_final, probes = function(
            f0,
            3,
            TAU,
            solid_kwargs("hard mask")["mask"],
            inlet=INLET,
            outlet=OutletSpec(method="convective", u_conv=u_conv),
            return_probes=True,
        )
        weights = WEIGHTS.float()
        value = (f_final * weights).sum() + sum((probe * weights).sum() for probe in probes)
        results[name] = {
            "forward": (f_final, *probes),
            "adjoint": torch.autograd.grad(value, [f0, u_conv]),
        }
    for mine, theirs in zip(results["kernel"]["forward"], results["eager"]["forward"], strict=True):
        torch.testing.assert_close(mine, theirs, rtol=FORWARD_TOL, atol=1e-8)
    for mine, theirs in zip(results["kernel"]["adjoint"], results["eager"]["adjoint"], strict=True):
        assert _relative(mine, theirs) < ADJOINT_TOL


def test_hard_limit_is_the_hard_mask_chain() -> None:
    """At ``epsilon = 1/64`` the soft chain and the hard chain return the same bits."""
    mask = solid_kwargs("hard mask")["mask"]
    soft = SampledGeometry.from_mask(mask, epsilon=1 / 64)
    x = _field()
    hard = triton_rollout(x, 2, TAU, mask, inlet=INLET, outlet=OUTLET, return_probes=True)
    smooth = triton_rollout(
        x, 2, TAU, None, soft=soft, inlet=INLET, outlet=OUTLET, return_probes=True
    )
    assert torch.equal(hard[0], smooth[0])
    assert all(torch.equal(a, b) for a, b in zip(hard[1], smooth[1], strict=True))
    drag_hard = sum(obstacle_force(p, mask)[0] for p in hard[1])
    weight = soft.solid_weight(NZ, NY, NX, dtype=torch.float32)
    drag_soft = sum(obstacle_force(p, weight)[0] for p in smooth[1])
    assert torch.equal(drag_hard, drag_soft)


def test_rejects_bad_arguments() -> None:
    x = _field()
    with pytest.raises(ValueError, match="tau must be > 0.5"):
        triton_differentiable_step(x, 0.5)
    with pytest.raises(TypeError, match="fp32-only"):
        triton_differentiable_step(x.double(), TAU)
    with pytest.raises(ValueError, match="not both"):
        triton_differentiable_step(x, TAU, solid_kwargs("hard mask")["mask"], soft=_soft())
    with pytest.raises(ValueError, match=r"\(19, nz, ny, nx\)"):
        triton_differentiable_step(x[:10], TAU)
    with pytest.raises(ValueError, match="tau must be a scalar"):
        triton_differentiable_step(x, torch.tensor([TAU, TAU]))
    with pytest.raises(ValueError, match="probe_start"):
        triton_rollout(x, 3, return_probes=True, probe_start=3)
