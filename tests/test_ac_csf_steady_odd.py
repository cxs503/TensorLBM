"""Steady shear witness for the real AC-CSF API (not a transient test)."""

import math

import torch


def independent_odd_reference(H, directions, weights):
    """Solve the odd-in-x population system with scalar streaming, not production streaming."""
    P = [q for q, c in enumerate(directions) if c[0] == 1]
    M = [directions.index([-1, directions[q][1], directions[q][2]]) for q in P]
    R = [P.index(directions.index([1, -directions[q][1], -directions[q][2]])) for q in P]
    w = weights[P, None]
    tau, nu = 0.8, 0.1
    F = 8 * nu * 0.02 / H**2

    def step(a, force):
        u = 2 * a.sum(0) + force / 2
        post = a + (3 * w * u - a) / tau + 3 * w * (1 - 0.5 / tau) * force
        out = torch.zeros_like(a)
        for k, q in enumerate(P):
            for y in range(H):
                dest = y + directions[q][1]
                if 0 <= dest < H:
                    out[k, dest] += post[k, y]
                else:
                    out[R[k], y] -= post[k, y]
        return out

    z = torch.zeros((len(P), H), dtype=torch.float64)
    eye = torch.eye(z.numel(), dtype=z.dtype)
    A = torch.stack([step(v.reshape_as(z), 0).flatten() for v in eye], dim=1)
    a = torch.linalg.solve(eye - A, step(z, F).flatten()).reshape_as(z)
    torch.testing.assert_close(step(a, F), a, atol=1e-12, rtol=0)
    return P, M, a, F


def test_api_steady_odd_witness():
    # Import actual package; there is no fallback or mocked production call.
    from tensorlbm.d3q19 import W_EXACT64, C
    from tensorlbm.phasefield.ac_csf_force_chain import ForceChainConfig, ac_csf_step

    c = C.to(torch.float64)
    errors = []
    for H in (8, 16, 32):
        P, M, a, F = independent_odd_reference(H, C.tolist(), W_EXACT64)
        phi = torch.ones((1, H, 1), dtype=torch.float64)
        f = (0.2 * W_EXACT64[:, None, None, None]).expand(19, 1, H, 1).clone()
        f[P, 0, :, 0] += a
        f[M, 0, :, 0] -= a
        kwargs = dict(
            rho_h=1.0,
            nu_h=0.1,
            beta=0.01,
            kappa=0.01,
            advance_phase_field=False,
            gravity=(F, 0.0, 0.0),
        )
        cfg = ForceChainConfig(hydro_closed_axes=(False, True, False))
        new, phase, diag = ac_csf_step(f, phi, config=cfg, **kwargs)
        torch.testing.assert_close(phase, phi, atol=0, rtol=0)
        torch.testing.assert_close((new[P, 0, :, 0] - new[M, 0, :, 0]) / 2, a, atol=1e-12, rtol=0)
        j = torch.einsum("qa,qzyx->a", c, new - f)
        torch.testing.assert_close(
            j + diag["wall_impulse"] - diag["force"].sum((1, 2, 3)),
            torch.zeros_like(j),
            atol=1e-12,
            rtol=0,
        )
        assert abs(float(diag["wall_impulse"][0]) - H * F) < 1e-12
        torch.testing.assert_close(new.sum(), f.sum(), atol=1e-12, rtol=0)
        y = torch.arange(H, dtype=torch.float64) + 0.5
        u = torch.einsum("q,qzyx->zyx", c[:, 0], new).flatten() + F / 2
        ref = F * y * (H - y) / (0.2)
        errors.append(float(torch.linalg.vector_norm(u - ref) / torch.linalg.vector_norm(ref)))
        periodic, _, pd = ac_csf_step(f, phi, **kwargs)
        assert "wall_impulse" not in pd
        assert abs(float(torch.einsum("q,qzyx->", c[:, 0], periodic - f)) - H * F) < 1e-12
    assert errors[-1] < 1e-3
    assert all(1.9 < math.log2(a / b) < 2.1 for a, b in zip(errors, errors[1:]))
