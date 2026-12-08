"""Sampled and functional soft solids: where the gradients come from and how exact.

``tensorlbm.soft_geometry.SoftGeometry`` differentiates analytic shapes.  The
two classes next to it take a *field*: :class:`SampledGeometry` (trilinear
resampling of a stored field; the samples, the pose and the temperature are
design variables) and :class:`FunctionalGeometry` (a callable that builds the
field from parameters, graph-connected).  This file checks, in float64
against central finite differences of a bounded three-step rollout with the
streamwise drag as objective:

* the stored samples (signed-distance field and voxel occupancy field);
* the pose (translation, scale) away from the interpolation kinks;
* the SDF temperature;
* a SUBOFF hull family through :mod:`tensorlbm.diff_voxelize`;
* one joint direction over samples, pose, temperature, inlet speed and ``tau``;

and pins exact properties: unit pose is an exact gather; the SDF of a voxel
mask reproduces the mask, stays at least half a cell from zero and is the
3-4-5 chamfer transform past 16^3 cells; at a sample of the field the
resampling has a kink and autograd returns one side's slope; samples beyond
the saturation band have an exactly zero gradient; and at ``epsilon <= 1/64``
the soft chain *is* the hard-mask chain bit for bit.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from tensorlbm.autograd_path import InletSpec, OutletSpec, obstacle_force, rollout
from tensorlbm.boundaries3d import sphere_mask
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.soft_geometry import FunctionalGeometry, SampledGeometry
from tests.gradcheck_kit import (
    autograd_of,
    central_fd,
    check_gradient,
    format_sweep,
    rel_error,
)

NZ, NY, NX = 8, 10, 20
CENTRE = (6.0, 5.0, 4.0)  # (cx, cy, cz)
RADIUS = 2.3
U_IN = 0.08
TAU = 0.8
EPSILON = 0.25
STEPS = 3
CPU = torch.device("cpu")
TOL = 1e-6
# the logistic weight is exactly 0/1 beyond this many temperatures (library band)
SATURATION = 30.0
# relative steps that stay above the rounding floor of a three-step rollout
SWEEP = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
SUBSET_STEPS = (1e-2, 1e-3, 1e-4, 1e-5)
SCALE = (1.3, 1.1, 1.15)
# the scaled pose above is 0.05 lattice units from its nearest kink at the far nodes
SCALE_STEPS = (1e-3, 1e-4, 1e-5, 1e-6)


def noisy_state(nz: int, ny: int, nx: int) -> torch.Tensor:
    """Rest state at ``U_IN`` plus a little noise: nothing is symmetric by accident."""
    ones = torch.ones(nz, ny, nx, dtype=torch.float64)
    zeros = torch.zeros_like(ones)
    gen = torch.Generator().manual_seed(23)
    noise = torch.rand((19, nz, ny, nx), generator=gen, dtype=torch.float64) - 0.5
    return equilibrium3d(ones, U_IN * ones, zeros, zeros) + 0.02 * noise


@pytest.fixture(scope="module")
def mask() -> torch.Tensor:
    return sphere_mask(
        NX, NY, NZ, cx=CENTRE[0], cy=CENTRE[1], cz=CENTRE[2], radius=RADIUS, device=CPU
    )


@pytest.fixture(scope="module")
def field(mask: torch.Tensor) -> torch.Tensor:
    return SampledGeometry.from_mask(mask).field


@pytest.fixture(scope="module")
def f0() -> torch.Tensor:
    return noisy_state(NZ, NY, NX)


def drag(soft, f: torch.Tensor, *, tau=TAU, ux=U_IN, steps: int = STEPS) -> torch.Tensor:
    """Streamwise drag summed over the probes of a bounded soft rollout."""
    inlet = InletSpec(ux=ux, method="zouhe")
    outlet = OutletSpec(method="convective")
    probes = rollout(
        f, steps, tau, None, soft=soft, inlet=inlet, outlet=outlet, return_probes=True
    )[1]
    return sum(obstacle_force(p, soft.solid_weight(NZ, NY, NX))[0] for p in probes)


def report(name: str, sweep: dict[float, float]) -> None:
    print(f"{name}: best {min(sweep.values()):.2e}  {format_sweep(sweep)}")


def check_direction(name, build, direction, f, *, steps=SWEEP, tol=TOL, **drag_kwargs):
    """``J(build(t * direction))`` at ``t = 0`` against its central difference."""
    sweep = check_gradient(
        lambda t: drag(build(t[0] * direction), f, **drag_kwargs),
        torch.zeros(1, dtype=torch.float64),
        tol=tol,
        steps=steps,
        name=name,
    )
    report(name, sweep)
    return sweep


def sdf(field0: torch.Tensor, **changes) -> SampledGeometry:
    base = {"kind": "sdf", "field": field0, "epsilon": EPSILON}
    return SampledGeometry(**(base | changes))


def scatter(index: torch.Tensor, values: torch.Tensor, shape) -> torch.Tensor:
    """Zeros of ``shape`` carrying ``values`` at the ``(3, k)`` long ``index``."""
    out = torch.zeros(shape, dtype=torch.float64)
    out[tuple(index)] = values
    return out


def sample_index(field0: torch.Tensor, distance: float) -> tuple[int, int, int]:
    """First sample whose distance from the surface is ``distance`` (lattice units)."""
    gap = (field0.abs() - distance).abs()
    return tuple(int(i) for i in torch.nonzero(gap == gap.min())[0])


# ---------------------------------------------------------------------------
# Exact properties of the resampling and of the mask distance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_unit_pose_is_an_exact_gather(field, dtype) -> None:
    leaf = field.to(dtype).clone().requires_grad_(True)
    values = SampledGeometry(field=leaf).values(NZ, NY, NX, dtype=dtype)
    assert torch.equal(values.detach(), field.to(dtype))
    probe = torch.arange(values.numel(), dtype=dtype).reshape(values.shape) / 7.0
    (grad,) = torch.autograd.grad((values * probe).sum(), leaf)
    assert torch.equal(grad, probe)


def test_trilinear_matches_grid_sample() -> None:
    """The resampling is ``grid_sample(bilinear, border, align_corners=True)``."""
    gen = torch.Generator().manual_seed(7)
    field = torch.rand((4, 5, 6), generator=gen, dtype=torch.float64)
    field = field.requires_grad_(True)
    offset, scale = (0.25, 0.4, -0.3), (1.3, 0.8, 1.1)
    values = SampledGeometry(field=field, offset=offset, scale=scale).values(7, 9, 11)
    axes = [torch.arange(n, dtype=torch.float64) for n in (7, 9, 11)]
    zz, yy, xx = torch.meshgrid(*axes, indexing="ij")
    u = ((zz - offset[0]) * scale[0], (yy - offset[1]) * scale[1], (xx - offset[2]) * scale[2])
    size = (4, 5, 6)
    grid = torch.stack([2 * u[k] / (size[k] - 1) - 1 for k in (2, 1, 0)], dim=-1)
    reference = F.grid_sample(
        field[None, None],
        grid[None],
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, 0]
    assert torch.allclose(values, reference, atol=1e-12, rtol=0.0)
    probe = torch.linspace(-1.0, 1.0, values.numel(), dtype=torch.float64).reshape(values.shape)
    (mine,) = torch.autograd.grad((values * probe).sum(), field)
    (theirs,) = torch.autograd.grad((reference * probe).sum(), field)
    assert torch.allclose(mine, theirs, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize(
    ("centre", "radius"),
    [((6.0, 5.0, 4.0), 2.3), ((5.5, 4.0, 3.0), 1.6), ((7.3, 5.4, 3.6), 1.1)],
)
def test_from_mask_reproduces_the_mask(centre, radius) -> None:
    mask = sphere_mask(
        NX, NY, NZ, cx=centre[0], cy=centre[1], cz=centre[2], radius=radius, device=CPU
    )
    geometry = SampledGeometry.from_mask(mask, epsilon=1 / 64)
    phi = geometry.field
    assert bool((phi[mask] < 0).all()) and bool((phi[~mask] > 0).all())
    assert float(phi.abs().min()) >= 0.5
    assert torch.equal(geometry.hard_mask(NZ, NY, NX), mask)
    weight = geometry.fluid_weight(NZ, NY, NX, dtype=torch.float32)
    assert bool(((weight == 0) | (weight == 1)).all())
    assert torch.equal(weight.bool(), ~mask)


def test_from_mask_slab_distances() -> None:
    """A slab spanning the box: the centre line sees only its two end faces."""
    mask = torch.zeros(NZ, NY, NX, dtype=torch.bool)
    mask[:, :, 2:6] = True
    phi = SampledGeometry.from_mask(mask).field[4, 5]
    x = torch.arange(NX, dtype=torch.float64)
    distance = torch.minimum((x - 1.5).abs(), (x - 5.5).abs())
    assert torch.equal(phi, torch.where(mask[4, 5], -distance, distance))


def face_centre_distance(mask: torch.Tensor) -> torch.Tensor:
    """Exact distance from every cell centre to the nearest boundary-face centre."""
    nz, ny, nx = mask.shape
    cell = torch.nonzero(torch.ones(nz, ny, nx, dtype=torch.bool)).double()
    faces = []
    for axis in range(3):
        near = [slice(None)] * 3
        far = [slice(None)] * 3
        near[axis] = slice(0, -1)
        far[axis] = slice(1, None)
        step = torch.zeros(3, dtype=torch.float64)
        step[axis] = 0.5
        first = torch.nonzero(mask[tuple(near)] != mask[tuple(far)]).double()
        faces.append(first + step)
    faces = torch.cat(faces)
    return torch.cdist(cell, faces).min(dim=1).values.reshape(nz, ny, nx)


def test_from_mask_large_mask_is_the_chamfer_distance() -> None:
    """Past 16^3 cells the distance is the 3-4-5 chamfer transform, not the exact one."""
    nz, ny, nx = 16, 16, 20
    mask = torch.zeros(nz, ny, nx, dtype=torch.bool)
    mask[4:12, 4:12, 5:15] = True
    assert mask.numel() > 16**3
    geometry = SampledGeometry.from_mask(mask)
    phi = geometry.field
    assert torch.equal(geometry.hard_mask(nz, ny, nx), mask)
    assert float(phi.abs().min()) >= 0.5
    assert bool((phi[mask] < 0).all()) and bool((phi[~mask] > 0).all())

    exact = face_centre_distance(mask)
    assert bool((phi.abs() <= 1.12 * exact).all())
    assert bool((phi.abs() >= 0.95 * exact).all())
    assert float((phi.abs() / exact).max()) > 1.05, "the chamfer error is not exercised"
    # an axis-aligned displacement is a straight run of face steps: exact, either side
    signed = torch.where(mask, -exact, exact)
    assert torch.equal(phi[8, 8, :], signed[8, 8, :])
    assert torch.equal(phi[:, 8, 10], signed[:, 8, 10])


def test_from_mask_rejects_a_mask_without_solid() -> None:
    with pytest.raises(ValueError, match="nothing is solid"):
        SampledGeometry.from_mask(torch.zeros(4, 4, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="3-D"):
        SampledGeometry.from_mask(torch.zeros(4, 4, 4, dtype=torch.bool)[0])


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_hard_limit_is_the_hard_mask_chain(mask, f0, dtype) -> None:
    """At ``epsilon = 1/64`` every weight is exactly 0 or 1: same bits as the mask."""
    soft = SampledGeometry.from_mask(mask, epsilon=1 / 64)
    x = f0.to(dtype)
    inlet, outlet = InletSpec(ux=U_IN, method="zouhe"), OutletSpec(method="convective")
    hard = rollout(x, 5, TAU, mask, inlet=inlet, outlet=outlet, return_probes=True)
    smooth = rollout(x, 5, TAU, None, soft=soft, inlet=inlet, outlet=outlet, return_probes=True)
    assert all(torch.equal(a, b) for a, b in zip(hard[1], smooth[1], strict=True))
    assert torch.equal(hard[0], smooth[0])
    drag_hard = sum(obstacle_force(p, mask)[0] for p in hard[1])
    weight = soft.solid_weight(NZ, NY, NX, dtype=dtype)
    drag_soft = sum(obstacle_force(p, weight)[0] for p in smooth[1])
    assert torch.equal(drag_hard, drag_soft)


def test_samples_beyond_saturation_have_exactly_zero_gradient(f0, field) -> None:
    """Thirty temperatures from the surface the logistic weight is exactly 0 or 1."""
    live = field.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(drag(SampledGeometry(field=live, epsilon=EPSILON), f0), live)
    far = field.abs() > SATURATION * EPSILON
    assert bool(far.any()) and bool((~far).any())
    assert bool((grad[far] == 0).all())
    assert bool((grad[~far] != 0).any())

    frozen = field.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(drag(SampledGeometry(field=frozen, epsilon=1 / 64), f0), frozen)
    assert bool((grad == 0).all())


# ---------------------------------------------------------------------------
# Gradients through the rollout
# ---------------------------------------------------------------------------


def test_field_samples_carry_the_drag_gradient(f0, field) -> None:
    gen = torch.Generator().manual_seed(0)
    direction = torch.rand(field.shape, generator=gen, dtype=torch.float64) - 0.5
    check_direction("sdf samples, all together", lambda d: sdf(field + d), direction, f0)

    # three samples on their own: on the surface, one cell out, two cells out
    distances = (0.5, 1.0, 2.0)
    index = torch.tensor([sample_index(field, d) for d in distances]).T
    print("picked samples |phi| =", [float(field[tuple(i)]) for i in index.T])
    sweep = check_gradient(
        lambda t: drag(sdf(field + scatter(index, t, field.shape)), f0),
        torch.zeros(len(distances), dtype=torch.float64),
        tol=TOL,
        steps=SUBSET_STEPS,
        name="sdf samples, three on their own",
    )
    report("sdf samples, three on their own", sweep)


def test_voxel_occupancy_carries_the_drag_gradient(f0, mask) -> None:
    occupancy = 0.5 + 0.3 * mask.to(torch.float64)

    def voxels(field0: torch.Tensor) -> SampledGeometry:
        return SampledGeometry(kind="weight", field=field0)

    gen = torch.Generator().manual_seed(3)
    direction = torch.rand(mask.shape, generator=gen, dtype=torch.float64) - 0.5
    check_direction("voxel occupancy, all together", lambda d: voxels(occupancy + d), direction, f0)

    # four voxels on their own: two solid, two fluid
    index = torch.cat((torch.nonzero(mask)[[0, 5]], torch.nonzero(~mask)[[0, 7]])).T
    sweep = check_gradient(
        lambda t: drag(voxels(occupancy + scatter(index, t, mask.shape)), f0),
        torch.zeros(4, dtype=torch.float64),
        tol=TOL,
        steps=SUBSET_STEPS,
        name="voxel occupancy, four voxels",
    )
    report("voxel occupancy, four voxels", sweep)


def test_pose_translation_carries_the_drag_gradient(f0, field) -> None:
    base = (0.25, 0.25, 0.25)
    offset_bound, scale_bound = sdf(field, offset=base).pose_margin(NZ, NY, NX)
    assert offset_bound > max(SWEEP) and scale_bound > 0.0

    def objective(t: torch.Tensor) -> torch.Tensor:
        return drag(sdf(field, offset=tuple(o + t[k] for k, o in enumerate(base))), f0)

    report(
        "pose translation",
        check_gradient(
            objective,
            torch.zeros(3, dtype=torch.float64),
            tol=TOL,
            steps=SWEEP,
            name="pose translation",
        ),
    )


def test_pose_scale_carries_the_drag_gradient(f0, field) -> None:
    """A zero offset puts the first node of every axis on a sample: the scale bound survives it."""
    offset_bound, scale_bound = sdf(field, scale=SCALE).pose_margin(NZ, NY, NX)
    assert offset_bound == 0.0
    assert scale_bound > max(SCALE_STEPS) * max(SCALE)

    def objective(t: torch.Tensor) -> torch.Tensor:
        scale = tuple(s * (1.0 + t[k]) for k, s in enumerate(SCALE))
        return drag(sdf(field, scale=scale), f0)

    report(
        "pose scale",
        check_gradient(
            objective,
            torch.zeros(3, dtype=torch.float64),
            tol=TOL,
            steps=SCALE_STEPS,
            name="pose scale",
        ),
    )


def test_pose_margin_counts_the_nodes_beyond_the_field(f0, field) -> None:
    """The nearest kink can belong to a node that reads a replicated border sample."""
    before = {"offset": (0.02, 0.25, 0.25), "scale": (3.2, 1.0, 1.0)}
    offset_bound, scale_bound = sdf(field, **before).pose_margin(NZ, NY, NX)
    # node 0 of the first axis reads u = -0.064, 0.064 before the first sample; the nodes
    # inside are 0.136 (node 1) and 0.25 (the other two axes) from theirs; the farthest
    # node from its shift is node 19 of the last axis, 18.75
    assert offset_bound == pytest.approx(0.064 / 3.2)
    assert scale_bound == pytest.approx(0.064 / 18.75)
    after = {"offset": (0.25, 0.25, -19.1)}
    offset_bound, scale_bound = sdf(field, **after).pose_margin(NZ, NY, NX)
    # node 0 of the last axis reads u = 19.1: 0.1 beyond the last sample; the farthest
    # node from its shift is node 19 of that axis, 38.1
    assert offset_bound == pytest.approx(0.1)
    assert scale_bound == pytest.approx(0.1 / 38.1)

    def value(pose: dict, node: tuple[int, int, int]) -> float:
        return float(sdf(field, **pose).values(NZ, NY, NX)[node])

    corner, last = (0, 5, 10), (5, 5, 0)
    held = value(before, corner)
    # inside the bound both nodes stay on their border sample; one step beyond, they leave it
    assert value(before | {"offset": (0.04, 0.25, 0.25)}, corner) == held
    assert value(after | {"offset": (0.25, 0.25, -19.2)}, last) == value(after, last)
    assert value(before | {"offset": (-0.01, 0.25, 0.25)}, corner) != held
    assert value(after | {"offset": (0.25, 0.25, -18.9)}, last) != value(after, last)

    def objective(t: torch.Tensor) -> torch.Tensor:
        pose = before | {"offset": (0.02 + t[0], 0.25, 0.25)}
        return drag(sdf(field, **pose), f0)

    report(
        "pose, nearest kink beyond the field",
        check_gradient(
            objective, torch.zeros(1, dtype=torch.float64), tol=TOL, steps=SWEEP, name="pose"
        ),
    )


def test_resampling_slope_at_a_sample(field) -> None:
    """At a sample the trilinear resampling has a kink; autograd returns one side's slope.

    Node ``d`` reads the field at ``u = (d - offset) * scale``.  With a zero offset
    every node of the axis sits on a sample.  Up to the last sample the clamps pass
    their gradient at the bound, so autograd returns the slope of the side on which
    ``u`` grows; on the last sample the index is clamped and it returns the slope of
    the shrinking side.  One row before the field the node reads the replicated
    border sample and does not move with the pose at all.
    """
    column = (slice(None), 5, 10)

    def column_at(entry: float | torch.Tensor) -> torch.Tensor:
        return sdf(field, offset=(entry, 0.25, 0.25)).values(NZ, NY, NX)[column]

    def slopes(entry: float) -> torch.Tensor:
        """Autograd derivative of every node of the column with respect to the offset."""
        leaf = torch.tensor(entry, dtype=torch.float64, requires_grad=True)
        values = column_at(leaf)
        nodes = [torch.autograd.grad(values[k], leaf, retain_graph=True)[0] for k in range(NZ)]
        return torch.stack(nodes)

    step = 1e-3
    base = column_at(0.0)
    growing = (base - column_at(-step)) / step  # u grows when the offset shrinks
    shrinking = (column_at(step) - base) / step
    autograd = slopes(0.0)
    torch.testing.assert_close(autograd[:-1], growing[:-1], rtol=0, atol=1e-10)
    torch.testing.assert_close(autograd[-1], shrinking[-1], rtol=0, atol=1e-10)
    # the two sides differ on every node: the comparisons tell the sides apart
    assert bool(((autograd[:-1] - shrinking[:-1]).abs() > 1e-6).all())
    assert abs(float(autograd[-1] - growing[-1])) > 1e-6

    before = slopes(1.0)  # node 0 reads u = -1, node k >= 1 reads u = k - 1
    assert before[0] == 0.0
    torch.testing.assert_close(before[1:], growing[:-1], rtol=0, atol=1e-10)
    assert column_at(1.0)[0] == column_at(2.0)[0]


def test_pose_kink_at_an_integer_offset(f0, field) -> None:
    """Nodes on samples: central differences straddle the kink, one-sided ones converge."""
    offset = (1.0, 0.25, 0.25)
    offset_bound, _ = sdf(field, offset=offset).pose_margin(NZ, NY, NX)
    assert offset_bound == 0.0
    direction = (0.36, -0.48, 0.8)

    def objective(t: torch.Tensor) -> torch.Tensor:
        moved = tuple(o + t[0] * d for o, d in zip(offset, direction))
        return drag(sdf(field, offset=moved), f0)

    x = torch.zeros(1, dtype=torch.float64)
    ad = float(autograd_of(objective, x)[0])
    # the central difference straddles the kink at every step and does not converge
    straddle = {
        step: rel_error(autograd_of(objective, x), central_fd(objective, x, step)) for step in SWEEP
    }
    report("pose across the kink, central difference", straddle)
    assert min(straddle.values()) > 0.1
    base = float(objective(x))

    def slope(side: float, step: float) -> float:
        moved = float(objective(torch.full((1,), side * step, dtype=torch.float64)))
        return side * (moved - base) / step

    growing = {step: slope(-1.0, step) for step in (1e-3, 1e-4, 1e-5)}
    shrinking = {step: slope(1.0, step) for step in (1e-3, 1e-4, 1e-5)}
    print("one-sided differences, u growing:", growing, "u shrinking:", shrinking, "autograd:", ad)
    errors = [abs(value - ad) / abs(ad) for value in growing.values()]
    assert errors[0] > errors[1] > errors[2] < 1e-4
    assert abs(shrinking[1e-5] - ad) > 0.5 * abs(ad)


def test_epsilon_carries_the_drag_gradient(f0, field) -> None:
    check_direction("epsilon", lambda e: sdf(field, epsilon=EPSILON + e), torch.tensor(EPSILON), f0)


def test_one_joint_direction(f0, field) -> None:
    """Samples, pose, temperature, inlet speed and ``tau`` moved together."""
    gen = torch.Generator().manual_seed(11)
    sample_dir = torch.rand(field.shape, generator=gen, dtype=torch.float64) - 0.5
    pose_dir = (0.36, -0.48, 0.8)
    scale_dir = (0.6, -0.8, 0.0)

    def objective(t: torch.Tensor) -> torch.Tensor:
        step = t[0]
        geometry = sdf(
            field + step * sample_dir,
            offset=tuple(0.25 + step * d for d in pose_dir),
            scale=tuple(1.0 + step * d for d in scale_dir),
            epsilon=EPSILON * (1.0 + step),
        )
        return drag(geometry, f0, tau=TAU * (1.0 + 0.1 * step), ux=U_IN * (1.0 + step))

    report(
        "joint direction",
        check_gradient(
            objective,
            torch.zeros(1, dtype=torch.float64),
            tol=TOL,
            steps=SWEEP,
            name="joint direction",
        ),
    )


def test_suboff_family_through_the_step() -> None:
    """The hull family of ``diff_voxelize`` drives the step without resampling."""
    from tensorlbm.ai.drag_cond import SuboffGrid
    from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES, DiffParams, suboff_component_sdfs

    nz, ny, nx = 16, 16, 32
    length = 19.2
    grid = SuboffGrid(nx=nx, ny=ny, nz=nz, cx=11.2, cy=8.0, cz=8.0, length=length)
    # half a lattice unit of smoothing, in the feet of the SDF
    epsilon = 0.5 * 14.291667 / length

    def hull(params: DiffParams) -> FunctionalGeometry:
        def field_fn(n_, y_, x_, dtype=None, device=None):
            return suboff_component_sdfs(
                grid, params, dtype=dtype or torch.float64, device=device or "cpu"
            )["solid"]

        return FunctionalGeometry("sdf", field_fn, epsilon=epsilon)

    def scaled(name: str, amount: torch.Tensor) -> DiffParams:
        base = DiffParams.from_values(None)
        values = {key: getattr(base, key) for key in DIFF_PARAM_NAMES}
        values[name] = values[name] * (1.0 + amount[0])
        return DiffParams(**values)

    f0 = noisy_state(nz, ny, nx)

    def drag_of(params: DiffParams) -> torch.Tensor:
        geometry = hull(params)
        probes = rollout(f0, 2, TAU, None, soft=geometry, return_probes=True)[1]
        return sum(obstacle_force(p, geometry.solid_weight(nz, ny, nx))[0] for p in probes)

    for name in ("r_over_l", "sail_scale"):
        for sign in (1.0, -1.0):
            label = f"SUBOFF {name} x (1 {'+' if sign > 0 else '-'} t)"
            sweep = check_gradient(
                lambda t: drag_of(scaled(name, sign * t)),
                torch.zeros(1, dtype=torch.float64),
                tol=TOL,
                steps=SUBSET_STEPS,
                name=label,
            )
            report(label, sweep)


# ---------------------------------------------------------------------------
# Rejected inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"field": torch.zeros(4, 5)}, "2 dims"),
        ({"field": [[0.0, 1.0], [0.0, 1.0]]}, "field must be a"),
        ({"field": torch.zeros(4, 5, 6, dtype=torch.int64)}, "float tensor"),
        ({"field": torch.zeros(1, 5, 6)}, "two samples"),
        ({"field": torch.full((2, 2, 2), float("nan"))}, "finite"),
        ({"kind": "level-set"}, "kind must be one of"),
        ({"epsilon": 0.0}, "epsilon must be > 0"),
        ({"offset": (0.0, 0.0)}, "three entries"),
        ({"scale": (1.0, 0.0, 1.0)}, "scale entries must be > 0"),
    ],
)
def test_sampled_geometry_rejects_bad_input(change, message) -> None:
    with pytest.raises(ValueError, match=message):
        SampledGeometry(**({"field": torch.zeros(2, 2, 2)} | change))


@pytest.mark.parametrize("value", (-0.1, 1.1))
def test_weight_field_must_be_an_occupancy(value) -> None:
    with pytest.raises(ValueError, match="solid occupancy"):
        SampledGeometry(kind="weight", field=torch.full((2, 2, 2), value, dtype=torch.float64))
    assert SampledGeometry(kind="weight", field=torch.full((2, 2, 2), 0.5)).kind == "weight"


def test_functional_geometry_rejects_bad_input() -> None:
    with pytest.raises(TypeError, match="callable"):
        FunctionalGeometry("sdf", None)
    with pytest.raises(ValueError, match="kind must be one of"):
        FunctionalGeometry("density", lambda nz, ny, nx, dtype=None, device=None: None)
    with pytest.raises(ValueError, match="epsilon must be > 0"):
        FunctionalGeometry("sdf", lambda nz, ny, nx, dtype=None, device=None: None, 0.0)
