import math

import torch
from tensorlbm.cac_lbm import iso_gradient_3d, iso_laplacian_3d, shifted_neighbors
from tensorlbm.d3q19 import OPPOSITE, C

from tensorlbm.rti3d_cac import CACRTI3D, CACRTIConfig


def test_halfway_stream_conserves_and_never_wraps():
    s = CACRTI3D(CACRTIConfig(nl=3, horizontal_walls=True))
    pdf = torch.rand((19, *s.shape), dtype=s.dtype)
    result = s.stream(pdf)
    torch.testing.assert_close(result.sum(), pdf.sum(), rtol=1e-14, atol=0)
    pdf.zero_()
    q = next(i for i, c in enumerate(C.tolist()) if c == [1, 0, 1])
    pdf[q, -1, 2, -1] = 1
    streamed = s.stream(pdf)
    assert streamed[int(OPPOSITE[q]), -1, 2, -1] == 1
    assert streamed.sum() == 1


def test_isotropic_stencil_matches_library_periodic():
    s = CACRTI3D(CACRTIConfig(nl=3), periodic_all=True)
    phi = torch.rand(s.shape, dtype=s.dtype)
    grad, lap = s.gradient_lap(phi)
    nb = shifted_neighbors(phi)
    torch.testing.assert_close(grad, torch.stack(iso_gradient_3d(nb, s.device)), atol=2e-15, rtol=0)
    torch.testing.assert_close(lap, iso_laplacian_3d(phi, nb), atol=2e-15, rtol=0)


def test_flat_pressure_matched_rest_and_conservation():
    for collision in ("trt", "mrt"):
        s = CACRTI3D(
            CACRTIConfig(nl=3, gravity_factor=0, perturbation="flat", collision=collision, tile_z=5)
        )
        s.initialize()
        d0 = s.diagnostic()
        assert d0["ma_max"] < 1e-12
        assert d0["p_span"] < 1e-12
        for _ in range(12):
            s.step()
        d = s.diagnostic()
        assert abs(d["phase_mass"] / d0["phase_mass"] - 1) < 1e-12
        assert d["rho_min"] > 0 and d["ma_max"] < 2e-4 * math.sqrt(3)
        assert d["p_span"] < 1e-4


def test_slabs_equal_whole_depth_with_dsm():
    torch.manual_seed(24)
    for collision in ("trt", "mrt"):
        s = CACRTI3D(CACRTIConfig(nl=3, dsm=True, tile_z=4, collision=collision))
        t = CACRTI3D(CACRTIConfig(nl=3, dsm=True, tile_z=99, collision=collision))
        s.initialize()
        t.initialize()
        for _ in range(3):
            s.step()
            t.step()
        torch.testing.assert_close(s.f, t.f, atol=2e-14, rtol=1e-12)
        torch.testing.assert_close(s.g, t.g, atol=2e-14, rtol=1e-12)
        torch.testing.assert_close(s.last_c, t.last_c, atol=1e-10, rtol=1e-9)


def test_slab_dsm_global_contraction_matches_existing_solver():
    torch.manual_seed(25)
    s = CACRTI3D(CACRTIConfig(nl=3, dsm=True, tile_z=4))
    u = torch.randn((3, *s.shape), dtype=s.dtype) * 0.005
    phi = torch.rand(s.shape, dtype=s.dtype)
    ref, _ = s.dsm_coeff(u), None
    # Same denominator and numerator, no per-slab coefficient fitting.
    from tensorlbm.rti3d_dsm import RTI3D

    direct, _ = RTI3D.dsm(s, u, 2 * phi - 1)
    torch.testing.assert_close(ref, direct, atol=2e-14, rtol=1e-12)


def test_mrt_zero_blend_is_trt_limit():
    trt = CACRTI3D(CACRTIConfig(nl=3, collision="trt", dsm=True, tile_z=4))
    mrt = CACRTI3D(CACRTIConfig(nl=3, collision="mrt", mrt_blend=0, dsm=True, tile_z=4))
    trt.initialize()
    mrt.initialize()
    for _ in range(5):
        trt.step()
        mrt.step()
    torch.testing.assert_close(trt.f, mrt.f, rtol=1e-11, atol=3e-14)
    torch.testing.assert_close(trt.g, mrt.g, rtol=1e-11, atol=3e-14)
