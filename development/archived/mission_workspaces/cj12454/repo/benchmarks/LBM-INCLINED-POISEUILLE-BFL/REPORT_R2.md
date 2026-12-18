# LBM-INCLINED-POISEUILLE-BFL R2 — FAIL (geometry invalid as periodic problem)

## 1. Problem and reference

Plane Poiseuille flow between two parallel no-slip plates whose normal is not a
lattice direction (wall slope m=1/3). Reference: exact steady solution
u(s) = G s (H-s) / (2 nu), u_max = G H^2/(8 nu) (Batchelor 1967, Sec. 4.2);
BFL second-order wall location (Bouzidi/Firdaouss/Ladd 2001; Lallemand/Luo
2003); wall shear tau_w = G H/2 (momentum balance). All three reference values
re-verified analytically — no correction needed.

## 2. Method and implementation

R2 replaced the R1 numpy port with tensorlbm production operators (reuse, no
re-invention):

- carrier: D2Q9 BGK `tensorlbm.solver.collide_bgk` + Guo source
  s_i = 3 w_i (c_i.F) (momentum source exactly F = G t, t = wall tangent);
- streaming: `tensorlbm.solver.stream` (periodic in x and y);
- BFL arm: `tensorlbm.boundary.interpolated_bounce_back.interpolated_bounce_back_2d`
  (2-point Bouzidi closure, alpha_bfl; wall Dirichlet value u_w = Lambda- F =
  (tau-1/2) F for BGK, OSS convention per the verified
  LBM-LINEAR-INTERPOLATED-BB-ALPHA benchmark m31407);
- staircase arm: `tensorlbm.boundary.boundaries.bounce_back_cells` (halfway);
- velocity: physical (OSS) convention u = sum f c / rho - F/2.

## 3. Parameters

G=1e-5, nu=1/6 (tau=1.0), m=1/3, H in {24,48} (spec) / {12} (diagnostic),
D2Q9, 40000 steps (spec) / 2000-10000 (diagnostic).

## 4. Comparison (diagnostic runs, 48x32, H=12, u_exact_max=1.08e-3)

| arm | steps | u_max | ratio | verdict |
|---|---|---|---|---|
| bfl | 10000 | 1.811e-4 | 0.168 | FAIL (gate: within 1% at H=48) |
| staircase | 2000 | -3.1e-6 | -0.003 | FAIL (backflow) |

Mass conserved to 1.3e-4 relative (bfl, 2000 steps); bfl u_max stable to
4 digits over the last 9000 steps (true steady state, not under-development).

## 5. Root cause (convergence/sensitivity evidence)

- The spec geometry "straight channel of slope 1/3, periodic in x only" is not
  a valid periodic problem. On the torus the band 0<=s<=H,
  s=(y-mx)/sqrt(1+m^2), is a double-wrapped diagonal band: m*nx=16 is not a
  multiple of ny=32, so the band closes only after two x-periods.
- The steady flow is not a simple Poiseuille flow: the column-wise u_max varies
  along x (1.6e-4 at x=0, 1.0e-4 at x=24, 1.8e-4 at x=47) and the global fluid
  u_max sits at the x-periodic wrap-around seam (s=11.7), not at the channel
  center. A simple Poiseuille channel would be uniform along x.
- Sensitivity: m=0 control run gives ratio 1.24 (fluid mask includes the wall
  rows y=0,H for m=0 — a separate mask artifact, m=0 not a valid control here).
- The staircase arm's backflow is consistent with the same geometric defect
  (the halfway wall on a wrapped band is not a closed no-slip surface).

## 6. Failure mode, artifacts, next step

fail_stage=geometry_validation. The solver and both BC arms are implemented and
stable; the case-spec geometry makes the reference inapplicable. Honest FAIL —
no tolerance was relaxed and no reference was altered.

Next round options: (a) doubly-periodic wrapped geometry as in
benchmarks/pending/staircase_wall_offset/run_inclined.py (d=wrap(x-y));
(b) finite channel with inlet/outlet BCs; (c) choose m,nx,ny with m*nx a
multiple of ny so the band is a simple closed channel.

Artifacts: benchmarks/LBM-INCLINED-POISEUILLE-BFL/{run.py,verdict.json},
runs/LBM-INCLINED-POISEUILLE-BFL/results_{bfl_long,med,m0}.json.
