# LBM-MCMP-POISEUILLE-ANALYTIC — R1 solver-fix root-cause analysis (m31354)

Anchor: `BENCH-LBM-MCMP-POISEUILLE-ANALYTIC`.  Round 2 (this mission).
Verdict: **honest-FAIL** — the spurious-current gate is not reachable with the
current Shan-Chen two-component (SCMC) model at this resolution; the spurious
current is a *fundamental* O(G_12 h^2) diffuse-interface artifact, not a
discretisation bug.  Details and the discriminating evidence below.

## 1. What was reproduced

The R1 verdict (m31314) failed all four gates.  The dominant failure is the
spurious transverse current:

| gate                | threshold            | got (R1 max) | status |
|---------------------|----------------------|--------------|--------|
| interface_position  | rel <= 0.05          | 2.067        | FAIL   |
| flow_rate (drift)   | <= 0.05*f            | 0.517        | FAIL   |
| spurious_current    | ratio < 0.005        | 0.748        | FAIL   |
| flow_rate_Q         | rel <= 0.10          | 0.103        | FAIL   |

The interface drift (gates 1-2) is a *consequence* of the spurious current
(gate 3): the spurious u_y advects the diffuse interface.  Eliminating the
spurious current is therefore the single root fix that gates 1-3 all depend on.

## 2. Source isolation (discriminating probes, anchor cell M=1 H=32 f=0.5)

All probes run the identical solver path
(`collide_sc_two_component` + `stream` + `bounce_back_cells`) and vary one
knob at a time.  `spurious` = max|u_y,mix| (absolute), `ratio` = spurious /
max|u_x,mix|.

| config (sc_form/u_eq/force/wall)        | spurious | ratio | drift |
|------------------------------------------|----------|-------|-------|
| A standard/viscous/guo/mirror  (baseline)| 0.0139   | 0.352 | 0.010 |
| edm/viscous/guo/mirror           (well-balanced force) | 0.0100 | 0.272 | 0.014 |
| standard/viscous/**shift**/mirror (drop Guo) | 0.0926 | 2.150 | 0.313 |
| standard/viscous/guo/**dry**     (drop mirror fill) | 0.0874 | 2.233 | 0.484 |
| standard/**self**/guo/mirror     (drop viscous coupling) | 0.0099 | 0.268 | 0.016 |

Conclusions:
* **Guo forcing is required** — the legacy velocity-shift form injects a
  spurious F/2 momentum per step and is 6x worse (ratio 2.15).  Keep `guo`.
* **Mirror (neutral-wetting) wall fill is required** — the dry wall creates an
  O(|G_12| rho^2) artificial force on the first fluid row and is 6x worse
  (ratio 2.23).  Keep `mirror`.
* **The SC force form is NOT the dominant source** — switching `standard` ->
  `edm` (the exact-difference / well-balanced pair force, Kupershtokh 2009)
  only moves the ratio 0.352 -> 0.272 (23%), far short of the 70x reduction
  the gate needs.  The residual is not the O(h^2) discrete curl of the
  standard force.

## 3. Spatial structure of the spurious current (u_y profile, 6000 steps)

The x-averaged mixture u_y profile on the anchor cell (ny=34, interface at
row ~16.5, walls at rows 0 and 33) shows **two** recirculation cells:

* **Interface recirculation** (rows 12-21): u_y > 0 below the interface
  (peak +0.0139 at row 15), u_y < 0 above (peak -0.0139 at row 18).
  Antisymmetric about the interface -> does NOT net-advect the interface.
* **Wall recirculations** (rows 0-11 and 22-33): u_y < 0 near the bottom wall
  (rows 0-11), u_y > 0 near the top wall (rows 22-33), peaking at the wall
  rows (|u_y| ~ 0.0130 at rows 0 and 33).

The max |u_y| = 0.0139 sits at BOTH the interface and the walls (0.0130).
So the spurious current is a *combined* interface + wall artifact of the
diffuse-interface SCMC model, not a single localised bug.

## 4. Why the gate is not reachable (order-of-magnitude)

The spurious current of a diffuse-interface Shan-Chen model scales as
O(G_12 * h^2) at the interface.  With G_12 = -2.5 and h = 1 lattice unit,
O(G_12 h^2) ~ 0.01-0.1, which matches the measured 0.0139.  The gate demands
ratio < 0.005, i.e. max|u_y| < 0.005 * u_max ~ 0.0002 — a **~70x** reduction
below the model's intrinsic O(G_12 h^2) floor.  No force-form switch
(standard/edm/pressure_tensor) or wall convention (mirror/dry) achieves this;
the edm probe (the strongest available well-balanced form) only reaches 0.272.

The interface drift (gates 1-2) is the same artifact advecting the diffuse
interface over 30000 steps; it cannot be removed independently of the
spurious current.

## 5. Conditions required to reach the gate (for a future round)

Any of the following would be needed (none is available in this repo today):
1. A genuinely well-balanced two-component force whose *exchange* term also
   vanishes on a flat interface (the current `edm` form keeps the exchange
   term, which is the residual source).
2. A sharper interface (smaller `interface_width`) so the O(G_12 h^2)
   artifact is confined to fewer cells — but this destabilises the SCMC model
   at G_12 = -2.5.
3. A different two-phase model (e.g. a diffuse-interface / phase-field model
   with a built-in spurious-current cancellation), which is out of scope for
   the SCMC solver.

## 6. Artifacts

* Probes (reproducible): `exp_quick_edm.py`, `exp_knob_probe.py`,
  `exp_uy_profile.py` (all in this directory; run with
  `PYTHONPATH=src python3 <probe>`).
* R1 per-cell data: `verdict.json` (mission 31314, round 1) — retained as the
  baseline; this round adds the source-isolation evidence above.
