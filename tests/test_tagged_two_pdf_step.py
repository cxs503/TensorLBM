import pytest
import torch

from tensorlbm.boundary.boundaries import bounce_back_cells
from tensorlbm.color_gradient_two_pdf import (
    advance_tagged_two_pdf,
    advance_two_pdf,
    colorgradient_two_pdf_step,
)
from tensorlbm.d2q9 import equilibrium
from tensorlbm.solver import stream


def test_tagged_two_pdf_real_step():
    rho = torch.ones((8, 10), dtype=torch.float64)
    zero = torch.zeros_like(rho)
    f = equilibrium(rho, zero, zero)
    g = equilibrium(rho * 0.5, zero, zero)
    tag = torch.zeros_like(f)
    tag[:, 3:5, 4:6] = f[:, 3:5, 4:6]
    mass = tag.sum()
    wall = torch.zeros_like(rho, dtype=torch.bool)
    wall[-1] = True

    def collision(a, b):
        return colorgradient_two_pdf_step(a, b, A=0.001, beta=0.1, gy=1e-5, solid_mask=wall)

    def boundary(a):
        return bounce_back_cells(a, wall)

    for _ in range(5):
        expected = advance_two_pdf(f, g, collision=collision, streaming=stream, boundary=boundary)
        f, g, tag = advance_tagged_two_pdf(
            f, g, tag, collision=collision, streaming=stream, boundary=boundary
        )
        torch.testing.assert_close(f, expected[0], rtol=0, atol=0)
        torch.testing.assert_close(g, expected[1], rtol=0, atol=0)
        torch.testing.assert_close(tag.sum(), mass, rtol=1e-12, atol=1e-12)
        assert (tag >= 0).all() and (tag <= f).all()


def test_tank_links_reflect_at_source_without_vertical_wrap():
    from benchmarks.water_entry.single_drop.colorg_water_entry import _tank_transport
    from tensorlbm.d2q9 import OPPOSITE, C

    wall = torch.zeros((7, 8), dtype=torch.bool)
    wall[[0, -1]] = True
    move, clear = _tank_transport(wall)
    # Every fluid link carries a unique integer. Build an independent push
    # result including both diagonal reflections and the periodic x seam.
    pdf = torch.arange(9 * 7 * 8, dtype=torch.float64).reshape(9, 7, 8) + 1
    pdf[:, wall] = 0
    expected = torch.zeros_like(pdf)
    for q, (cx, cy) in enumerate(C.tolist()):
        for y in range(1, 6):
            for x in range(8):
                if y + cy in (0, 6):
                    expected[OPPOSITE[q], y, x] = pdf[q, y, x]
                else:
                    expected[q, y + cy, (x + cx) % 8] = pdf[q, y, x]
    result = clear(move(pdf))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert result.sum() == pdf.sum()


def test_bounded_recolor_conserves_species_and_directional_total():
    from benchmarks.water_entry.single_drop.colorg_water_entry import (
        _tank_transport,
        init_water_entry,
    )

    f, g, _, _ = init_water_entry(120, 160, 40, 1.0, 1000.0, 1.0, 4.0, torch.device("cpu"))
    wall = torch.zeros_like(f[0], dtype=torch.bool)
    wall[[0, -1]] = True
    move, clear = _tank_transport(wall)
    kwargs = dict(nu_a=5.0, nu_b=5.0, A=0.0, beta=0.5, gy=1e-4, solid_mask=wall)
    f, g = clear(f), clear(g)
    # The first collision has adequate donors and must be unchanged.
    p, q = colorgradient_two_pdf_step(f, g, **kwargs)
    a, b = colorgradient_two_pdf_step(f, g, recolor="bounded_iso", **kwargs)
    torch.testing.assert_close(a, p, rtol=0, atol=0)
    torch.testing.assert_close(b, q, rtol=0, atol=0)
    f, g = clear(move(a)), clear(move(b))
    p, q = colorgradient_two_pdf_step(f, g, **kwargs)
    assert q.min() < 0 and (p + q).min() >= 0  # active limiter control
    a, b = colorgradient_two_pdf_step(f, g, recolor="bounded_iso", **kwargs)
    assert a.min() >= 0 and b.min() >= 0
    for got, target in ((a.sum(0), f.sum(0)), (b.sum(0), g.sum(0)), (a + b, p + q)):
        torch.testing.assert_close(got, target, rtol=2e-14, atol=1e-14)


def test_tank_tagged_equal_density_control():
    from benchmarks.water_entry.single_drop.colorg_water_entry import run_water_entry

    result = run_water_entry(20, 1.0, 1.0, 5.0, 5.0, 0.0, 0.5, 1e-4, 1.0, 12, tagged_probe=True)
    assert result["stable"] and result["pdf_failure"] is None
    assert not result["physical_validation"]
    assert result["mass_drift_a_per_step"] < 1e-11
    assert result["mass_drift_b_per_step"] < 1e-11
    history = result["tag_history"]
    assert history[-1]["step"] == 12
    assert abs(history[-1]["tagged_mass"] - history[0]["tagged_mass"]) < 1e-10


def test_signed_total_cannot_be_fixed_by_recoloring():
    from benchmarks.water_entry.single_drop.colorg_water_entry import _invalid_pdfs
    from tensorlbm.color_gradient_two_pdf import _bounded_recolor_transfer

    a = torch.ones((9, 2, 3), dtype=torch.float64)
    b = a.clone()
    a[5, 1, 2] = -2.0
    amount = torch.zeros_like(a)
    amount[5], amount[7] = 3.0, -3.0
    transfer = _bounded_recolor_transfer(amount, a, b)
    failures = _invalid_pdfs(a + transfer, b - transfer)
    assert failures["total"] == {"minimum": -1.0, "qyx": [5, 1, 2]}
    assert _invalid_pdfs(b, b) is None
    b[3, 0, 1] = torch.nan
    assert _invalid_pdfs(a, b)["b"]["nonfinite_qyx"] == [3, 0, 1]


@pytest.mark.parametrize("geometry", ["layer", "drop"])
@pytest.mark.parametrize("ratio", [1.0, 1000.0])
def test_quiescent_first_step_pressure_control(geometry, ratio):
    """Separate the initial pressure impulse from wall leakage and segregation."""
    from benchmarks.water_entry.single_drop.colorg_water_entry import _tank_transport
    from tensorlbm.color_gradient_density_ratio import init_droplet_ratio, init_stratified_ratio
    from tensorlbm.color_gradient_two_pdf import two_pdf_macros
    from tensorlbm.d2q9 import C

    if geometry == "layer":
        f, g = init_stratified_ratio(120, 32, ratio, 1.0, width=4.0)
    else:
        f, g = init_droplet_ratio(120, 20, ratio, 1.0, width=4.0)
    wall = torch.zeros_like(f[0], dtype=torch.bool)
    wall[[0, -1]] = True
    move, clear = _tank_transport(wall)
    f, g = clear(f), clear(g)
    rho0 = (f + g).sum(0)
    cy2 = C[:, 1].square().view(9, 1, 1)
    p0 = ((f + g) * cy2).sum(0)
    tol = 32 * torch.finfo(f.dtype).eps
    torch.testing.assert_close(p0, rho0 / 3, rtol=tol, atol=tol)
    a, b = colorgradient_two_pdf_step(
        f, g, nu_a=5.0, nu_b=5.0, A=0.0, beta=0.0, gx=0.0, gy=0.0, solid_mask=wall
    )
    _, _, rho, _, ux, uy = two_pdf_macros(clear(move(a)), clear(move(b)))
    if geometry == "layer":
        # Each vertical half of the D2Q9 stencil carries rho/6.
        expected = (rho0[1:-3] - rho0[3:-1]) / (6 * rho[2:-2])
        torch.testing.assert_close(uy[2:-2], expected, rtol=tol, atol=tol)
    speed = torch.hypot(ux, uy).max()
    if ratio == 1.0:
        assert speed < tol
    else:
        assert speed > 0.1  # negative control for the current equal-sound-speed model

    # Kinematic control only: match the initial normal stress by scaling
    # moving A populations, returning the balance to rest. Stream once
    # without collision. This does not define a time-evolving pressure model.
    matched = f / ratio
    matched[0] += (1.0 - 1.0 / ratio) * f.sum(0)
    torch.testing.assert_close(matched.sum(0), f.sum(0), rtol=tol, atol=tol)
    pressure = ((matched + g) * cy2).sum(0)
    torch.testing.assert_close(
        pressure[~wall], torch.full_like(pressure[~wall], 1 / 3), rtol=tol, atol=tol
    )
    _, _, _, _, vx, vy = two_pdf_macros(clear(move(matched)), clear(move(g)))
    assert torch.hypot(vx, vy).max() < tol
