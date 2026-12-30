"""Real collision regression; independent direction-wise moment reduction."""
import itertools
import math
import unittest

import torch

from tensorlbm.collision_precision import _round_four_moments, collide_bgk3d_mixed
from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.solver3d import collide_bgk3d, stream3d


def residual(before, after):
    delta = before.double() - after.double()
    return torch.stack(
        [delta.sum(dim=0)] + [
            (delta * C[:, k].reshape(19, 1, 1, 1)).sum(dim=0)
            for k in range(3)
        ]
    )


class MixedCollisionTest(unittest.TestCase):
    def setUp(self):
        z, y, x = torch.meshgrid(
            *(torch.arange(5, dtype=torch.float32) for _ in range(3)),
            indexing="ij",
        )
        rho = 1 + 0.03 * torch.sin(x) * torch.cos(y)
        self.f = equilibrium3d(
            rho, 0.03 + 0.015 * torch.sin(y), 0.01 * torch.cos(z),
            torch.zeros_like(rho),
        )
        # Streaming makes the next collision genuinely non-equilibrium.
        self.f = stream3d(self.f)

    def test_adjacent_rounding_and_all_four_moments(self):
        f = self.f
        original = f.clone()
        ideal = collide_bgk3d(f.reshape(19, 1, 1, -1).double(), 0.7).reshape_as(f)
        nearest = collide_bgk3d_mixed(f, 0.7, chunk_cells=125)
        candidate = collide_bgk3d_mixed(
            f, 0.7, policy="four_moment", chunk_cells=125
        )
        self.assertTrue(torch.equal(f, original))
        self.assertTrue(torch.equal(nearest, ideal.float()))
        self.assertEqual(candidate.dtype, torch.float32)
        self.assertEqual(candidate.shape, f.shape)
        self.assertTrue(torch.isfinite(candidate).all())
        self.assertTrue((candidate >= 0).all())
        adjacent = torch.nextafter(
            nearest, torch.where(ideal > nearest.double(), float("inf"), -float("inf"))
        )
        self.assertTrue(((candidate == nearest) | (candidate == adjacent)).all())
        baseline = residual(f, nearest).abs()
        result = residual(f, candidate).abs()
        self.assertTrue((result <= baseline + 1e-15).all())
        self.assertTrue(result.sum() <= baseline.sum() + 1e-15)
        print("independent residual L1 nearest/candidate:", baseline.sum().item(), result.sum().item())

    def test_periodic_real_steps(self):
        f = self.f
        for _ in range(12):
            nearest = collide_bgk3d_mixed(f, 0.7, chunk_cells=31)
            candidate = collide_bgk3d_mixed(
                f, 0.7, policy="four_moment", chunk_cells=31
            )
            self.assertTrue(
                (residual(f, candidate).abs() <= residual(f, nearest).abs() + 1e-15).all()
            )
            f = stream3d(candidate)
        self.assertTrue(torch.isfinite(f).all())

    def test_consensus_reflection_on_identical_ideal(self):
        original = self.f.reshape(19, -1).double()
        ideal = collide_bgk3d(
            original.reshape(19, 1, 1, -1), 0.7
        ).reshape_as(original)
        candidate = _round_four_moments(original, ideal, consensus=True)
        transformed_velocities = []
        for axis in range(3):
            reflected = C.clone()
            reflected[:, axis] *= -1
            transformed_velocities.append(reflected)
        transformed_velocities.extend((C[:, [1, 0, 2]], C[:, [2, 1, 0]]))
        for velocities in transformed_velocities:
            permutation = (
                (velocities[:, None, :] == C[None, :, :]).all(dim=-1)
                .to(torch.int64).argmax(dim=1)
            )
            transformed = _round_four_moments(
                original[permutation], ideal[permutation], consensus=True
            )
            self.assertTrue(torch.equal(transformed, candidate[permutation]))

        # A real perturbed, streamed BGK input must retain all four local
        # guarantees and the same exact output on the public opt-in path.
        public = collide_bgk3d_mixed(
            self.f, 0.7, policy="four_moment_consensus", chunk_cells=125
        )
        self.assertTrue(torch.equal(public, candidate.reshape_as(self.f)))
        nearest = ideal.float().reshape_as(self.f)
        before, after = residual(self.f, nearest).abs(), residual(self.f, public).abs()
        self.assertTrue((after <= before + 1e-15).all())
        self.assertTrue(after.sum() < before.sum())
        self.assertTrue((public >= 0).all())


    def test_cost_consensus_reflection_and_local_invariant(self):
        original = self.f.reshape(19, -1).double()
        ideal = collide_bgk3d(original.reshape(19, 1, 1, -1), 0.7).reshape_as(original)
        candidate = _round_four_moments(original, ideal, consensus=True, cost_tiebreak=True)
        for axes in ((1, 0, 2), (2, 1, 0), (0, 1, 2)):
            velocities = C[:, list(axes)].clone()
            velocities[:, 0] *= -1
            permutation = ((velocities[:, None, :] == C[None, :, :]).all(-1)
                           .to(torch.int64).argmax(1))
            actual = _round_four_moments(original[permutation], ideal[permutation],
                                         consensus=True, cost_tiebreak=True)
            self.assertTrue(torch.equal(actual, candidate[permutation]))
        public = collide_bgk3d_mixed(self.f, 0.7, policy="four_moment_consensus_cost")
        self.assertTrue(torch.equal(public, candidate.reshape_as(self.f)))
        self.assertTrue((residual(self.f, public).abs() <=
                         residual(self.f, ideal.float().reshape_as(self.f)).abs() + 1e-15).all())
        self.assertTrue((public >= 0).all())

    def test_cost_consensus_independent_pair_oracle(self):
        original = self.f.reshape(19, -1).double()
        ideal = collide_bgk3d(original.reshape(19, 1, 1, -1), 0.7).reshape_as(original)
        actual = _round_four_moments(original, ideal, consensus=True, cost_tiebreak=True)
        nearest = ideal.float()
        velocity = [(1, *map(int, v)) for v in C.tolist()]
        for cell in range(original.shape[1]):
            source = original[:, cell].tolist()
            target = ideal[:, cell].tolist()
            baseline = nearest[:, cell].tolist()

            def moments(state):
                return tuple(math.fsum((a-b)*v[k] for a,b,v in
                                       zip(source, state, velocity)) for k in range(4))

            baseline_residual = moments(baseline)
            adjacent = {}
            for d, (a, b) in enumerate(zip(target, baseline)):
                if a == b:
                    continue
                n = float(torch.nextafter(nearest[d, cell],
                          torch.tensor(float("inf") if a > b else -float("inf"))))
                if math.isfinite(n) and n >= 0 and (n-a)*(a-b) >= 0:
                    adjacent[d] = n
            best_key = None
            winners = []
            for length in (1, 2):
                for pair in itertools.combinations(adjacent, length):
                    state = baseline.copy()
                    for d in pair:
                        state[d] = adjacent[d]
                    r = moments(state)
                    score = sum(map(abs, r))
                    if any(abs(a)>abs(b) for a,b in zip(r, baseline_residual)) or score >= sum(map(abs, baseline_residual)):
                        continue
                    cost = sum(1 - 2*abs(target[d]-baseline[d])/abs(adjacent[d]-baseline[d]) for d in pair)
                    key = (score, cost)
                    if best_key is None or key < best_key:
                        best_key, winners = key, [set(pair)]
                    elif key == best_key:
                        winners.append(set(pair))
            state = baseline.copy()
            if winners:
                for d in set.intersection(*winners):
                    state[d] = adjacent[d]
            r = moments(state)
            if any(abs(a)>abs(b) for a,b in zip(r, baseline_residual)) or sum(map(abs,r)) >= sum(map(abs,baseline_residual)):
                state = baseline
            self.assertEqual(actual[:, cell].tolist(), state)

    def test_public_cost_consensus_all_lattice_symmetries(self):
        for tau in (0.55, 0.7, 1.1):
            reference = collide_bgk3d_mixed(self.f, tau, policy="four_moment_consensus_cost")
            for axes in itertools.permutations(range(3)):
                for signs in itertools.product((-1, 1), repeat=3):
                    velocities = C[:, list(axes)] * torch.tensor(signs)
                    perm = ((velocities[:, None, :] == C[None, :, :]).all(-1)
                            .to(torch.int64).argmax(1))
                    result = collide_bgk3d_mixed(self.f[perm], tau, policy="four_moment_consensus_cost")
                    self.assertTrue(torch.equal(result, reference[perm]))

    def test_scope_rejections(self):
        for f in (self.f.double(), self.f.clone().requires_grad_(), -self.f):
            with self.assertRaises(ValueError):
                collide_bgk3d_mixed(f, 0.7)
        with self.assertRaises(ValueError):
            collide_bgk3d_mixed(self.f, 0.5)
        with self.assertRaises(ValueError):
            collide_bgk3d_mixed(self.f, 0.7, policy="unknown")


if __name__ == "__main__":
    unittest.main()
