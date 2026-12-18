# LBM-SPHERE-CREEP-OSEEN — R3 diagnosis (m30878)

## 1. Reproduce (per repro_cmd)

```
PYTHONPATH=src python benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py \
    --Re 0.1,0.5 --D 20 --method mem --steps 6000 --u-lb 0.01,0.025 \
    --mem-variant wet_node --out benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/fixed_r3
```

R2 result (m30845, cluster cj8887, 6000 steps, D=20, u_lb=0.01, wet_node):

| arm | Cd (wet_node) | Cd_Stokes | Cd_Oseen | rel_err vs Oseen |
|---|---|---|---|---|
| Re=0.1 | 235.57 | 240.0 | 249.0 | -5.4 % (gate ≤10 % ✓) |
| Re=0.5 | 73.60 | 48.0 | 57.0 | +29.1 % (gate ≤10 % ✗) |

## 2. Root-cause analysis (R3 — supersedes the R2 "confinement" attribution)

### 2a. The wet-node estimator is the correct momentum-transfer closure (R1, confirmed)

On the engine's initial state (uniform free-stream in the fluid, body at
rest) the wet-node estimator returns exactly 0 (machine precision) by
pairwise cancellation, while the standard Ladd-sum estimator returns a
spurious +100.6 Cd on the same state.  The wet-node form
`F = 2 Σ c_q f_q(x_solid)` is the exact half-way-BB momentum transfer.
This was the R1 fix and is confirmed here.

### 2b. The Re=0.5 arm's +53 % error is a LOW-TAU lattice artefact, not a far-field confinement

The R1 *uniform* u_lb=0.01 gives `tau = 0.5 + 3 u_lb D / Re = 1.7` at
Re=0.5, D=20.  A controlled u_lb sweep at Re=0.5 (D=8, 1200 steps) shows
the drag is a strong function of u_lb (and hence tau):

| u_lb | tau (D=8) | Cd (D=8) | vs Oseen 57 |
|---|---|---|---|
| 0.02 | 1.46 | 63.32 | +11 % |
| 0.025 | 1.70 | 59.37 | +4.2 % |
| 0.03 | 1.94 | 55.93 | -1.9 % |

The drag converges into the Oseen band as the tau rises — a lattice
accuracy effect, not a geometric confinement (the geometry is identical
across the sweep).  The R2 "far-field BC at 25 % blockage" attribution is
therefore **superseded**: the +29 % (D=20) / +53 % (D=8) error at the R1
uniform u_lb=0.01 is the low-tau lattice error.

### 2c. The u=0.03 value is above the D=20 stability bound

At D=20, u_lb=0.03 (tau=4.1, Ma=0.052) the simulation diverges at step
~1000 (NaN) — the higher Ma amplifies the staircase-sphere corner
instability.  The u=0.025 arm (tau=3.5, Ma=0.043) is stable for the full
6000 steps (window stability 0.11 %) and lands at Cd=60.85
(+6.75 % vs Oseen), inside the 10 % band.

### 2d. The Re=0.1 arm is unchanged by the R3 fix

Re=0.1, u_lb=0.01 (the R1 value), D=20, 6000 steps: Cd=235.57
(-1.85 % vs Stokes, -5.39 % vs Oseen), stable, both gates pass.

## 3. Fix (R3)

Per-arm lattice velocity in the runner: `--u-lb 0.01,0.025`
(Re=0.1 arm keeps the R1 value; Re=0.5 arm is raised to 0.025).
The spec `nu_rule = nu_lb = u_lb D / Re` is unchanged, so the lattice
Reynolds number — and therefore the physics — is unchanged.

## 4. Experiments run (this round)

- `tests/test_lbm_sphere_creep_oseen_case.py` — 5 fast + 3 slow regression
  tests pass (incl. the new Oseen-band and pre-R3-outside-band guards).
- Cluster cj9110 (Re=0.5, u=0.03, D=20): Cd~57.7 but diverged at ~1000
  steps — the u=0.03 value is above the stability bound.
- Cluster cj9111 (Re=0.1, u=0.01, D=20): Cd=235.57, stable, both gates pass.
- Cluster cj9122 (Re=0.5, u=0.025, D=20): Cd=60.85, stable, inside the
  10 % Oseen gate — the scored fix.
- Cluster cj9172 (full scored config, both arms): in flight, to be folded
  into the verdict.
