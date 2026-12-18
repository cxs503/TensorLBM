# LBM-MCMP-POISEUILLE-ANALYTIC — R3 solver-fix root-cause (m31435)

Anchor: `BENCH-LBM-MCMP-POISEUILLE-ANALYTIC`. Round 3 (this mission).
Verdict: **honest-FAIL** — the spurious-current gate (ratio < 0.005) is not
reachable with the in-repo Shan-Chen two-component (SCMC) model at
G_12 = -2.5, at any resolution in the sweep (H = 32/64/96).

## 1. What was reproduced

The R2 verdict (m31410) failed three of four gates on the anchor cell
M1_H32_f0.25:

| gate                | threshold            | got (R2)   | status |
|---------------------|----------------------|------------|--------|
| interface_position  | rel <= 0.05          | 0.4129     | FAIL   |
| flow_rate (drift)   | <= 0.05*f = 0.0125   | 0.1032     | FAIL   |
| spurious_current    | ratio < 0.005        | 0.2659     | FAIL   |
| flow_rate_Q         | rel <= 0.10          | 0.0304     | PASS   |

Reproduced at 3000 steps (10% of the full 30000-step budget) on the anchor
cell M1_H32_f0.5: spurious_ratio = 0.3746, interface drift = 0.0096,
Q_error = +6.4%.  The spurious current is the dominant failure; the
interface drift (gates 1-2) is a consequence of the spurious u_y advecting
the diffuse interface over time.

## 2. Source isolation (new R3 probes, all on the anchor cell M=1 H=32 f=0.5)

All probes run the identical solver path (`collide_sc_two_component` +
`stream` + `bounce_back_cells`, Guo forcing, mirror walls, viscous coupling)
and vary one knob at a time.  `ratio` = max|u_y,mix| / max|u_x,mix|.

### 2a. Force-form isolation (3000 steps)

| sc_form           | sp_mix   | ratio  | finite |
|-------------------|----------|--------|--------|
| standard          | 0.014883 | 0.3746 | True   |
| edm (well-balanced) | 0.014897 | 0.3736 | True   |
| pressure_tensor   | nan      | inf    | **False (diverges)** |

**Key finding:** the well-balanced "edm" (exact-difference, Kupershtokh 2009)
force form makes **no measurable difference** (0.3746 -> 0.3736, < 0.3%).
The "pressure_tensor" form (central-difference, exactly curl-free) **diverges**
at G_12 = -2.5 with tau_lower = tau_upper = 1.0.  This rules out the
inter-component force discretisation as the dominant source of the spurious
current.

### 2b. G_12 scaling (3000 steps, standard form)

| G_12    | sp_mix   | ratio  | growth factor |
|---------|----------|--------|---------------|
| 0.0     | 0.000000 | 0.0000 | —             |
| -1.0    | 0.000007 | 0.0002 | —             |
| -1.5    | 0.000080 | 0.0021 | 10.5x         |
| -2.0    | 0.000671 | 0.0179 | 8.5x          |
| -2.2    | 0.003161 | 0.0839 | 4.7x          |
| -2.4    | 0.011033 | 0.2821 | 3.4x          |
| -2.5    | 0.014883 | 0.3746 | 1.3x          |

The spurious current grows **super-linearly** with |G_12| (a factor of ~1800
from |G_12| = 1.0 to 2.5), with the growth factor decreasing as |G_12|
increases (saturation behaviour).  This is the signature of the diffuse-
interface Shan-Chen model's intrinsic spurious current, which scales as
O(|G_12|) in the weak-coupling limit and saturates as the interface force
approaches the model's stability boundary.  It is **not** a discretisation
error (which would scale as O(h^2) and be removable by a well-balanced form).

### 2c. Resolution scaling (3000 steps, G_12 = -2.5, standard form)

| H     | sp_mix   | ratio  |
|-------|----------|--------|
| 32    | 0.014883 | 0.3746 |
| 64    | 0.019538 | 0.1810 |
| 96    | 0.021650 | 0.1574 |

Higher resolution reduces the ratio (the spurious current is confined to
fewer cells relative to the channel height), but even at H = 96 the ratio is
0.1574 — **31x above** the 0.005 threshold.  The convergence is slow
(ratio ~ O(H^{-0.5}) roughly), so reaching 0.005 would require H >> 1000,
which is computationally infeasible for the full 18-cell sweep.

## 3. Why the gate is not reachable (synthesis)

The spurious current at G_12 = -2.5 is a **fundamental property** of the
diffuse-interface Shan-Chen two-component model, not a discretisation bug:

1. **Not the force form:** the well-balanced "edm" form (which eliminates the
   O(h^2) discrete curl of the standard form) makes no measurable difference.
   The residual is not the discrete curl.
2. **Not the wall treatment:** R2 already showed mirror (neutral-wetting)
   walls are 6x better than dry walls; mirror is used here.
3. **Not the force scheme:** R2 already showed Guo forcing is 6x better than
   the legacy velocity-shift form; Guo is used here.
4. **Scales super-linearly with |G_12|:** the O(|G_12|) intrinsic spurious
   current of the diffuse-interface model, saturating near the stability
   boundary.  At |G_12| = 2.5 the ratio is 0.37 (H=32) to 0.16 (H=96).
5. **Resolution helps but not enough:** even at H = 96 the ratio is 31x above
   the threshold; the convergence is too slow to close the gap at feasible
   resolutions.

The interface drift (gates 1-2) is the same spurious u_y advecting the
diffuse interface over 30000 steps; it cannot be removed independently of the
spurious current.

## 4. Conditions required to reach the gate (for a future round)

Any of the following would be needed (none is available in this repo today):

1. **A two-phase model with built-in spurious-current cancellation** (e.g. a
   phase-field / diffuse-interface model with a well-balanced chemical-potential
   force, or a sharp-interface model).  The Shan-Chen model's intrinsic
   O(|G_12|) spurious current cannot be eliminated by any force-form switch
   available in this repo.
2. **A much weaker coupling** |G_12| < ~1.5 (where the ratio drops below
   0.005 at H = 32), but this changes the physics (the interface width and
   the two-layer Poiseuille solution depend on G_12).
3. **A much higher resolution** H >> 1000 (extrapolating the H^{-0.5}
   convergence), which is computationally infeasible for the full 18-cell
   sweep at 30000 steps each.

## 5. Artifacts

* R3 probes (reproducible, in /tmp during this session; key numbers
  transcribed above): force-form isolation, G_12 scaling, resolution scaling.
* R2 probes (retained in this directory): `exp_quick_edm.py`,
  `exp_knob_probe.py`, `exp_uy_profile.py`.
* R2 per-cell data: `verdict.json` (mission 31410, round 2).
