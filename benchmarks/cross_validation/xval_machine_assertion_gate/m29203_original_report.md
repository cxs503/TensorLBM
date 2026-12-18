# XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS — machine-asserted cross-validation gate

**Anchor**: `XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS` · **Repo**: TensorLBM · **Mission**: m29203 (rework of m18160, round 2 of the two-round method)
**Owner precision standard**: error > 15 % vs the external anchor is unacceptable.

## 1. Problem setup and reference sources

TensorLBM ships cross-validation *cases* (`src/tensorlbm/verification/xval/`) that
declare acceptance thresholds, but before this anchor was closed:

1. **no test executed the physics cases and asserted the thresholds** — the
   declared "<15 %" contract was documentation, not a machine-checked claim;
2. **no CI step ran the gate** — the contract could rot silently;
3. **no fail-closed assertion semantics** — the registry decided pass/fail with
   `metric > threshold`; in IEEE-754 `nan > 0.15` is `False`, so a diverged
   (all-NaN) run was certified as *PASS*.

The OSS cross-reference (`ebinan92/Fingering_dynamics`, oss_inventory tier 1)
is the negative exemplar of this exact pattern: genuine physics, *zero*
quantitative validation, zero tests, no CI. The mature counter-pattern was read
from `pylbm` (oss-cache): committed reference/baseline data under `tests/`,
pytest suites that execute the physics, and a CI workflow that runs them on
every push/PR.

External anchors used by the gate (recorded per case in `results.json`):

| case | anchor | source |
|---|---|---|
| `poiseuille_2d_H16` | u(y) = g/(2ν)·y(H−y) | exact solution, body-force driven; Guo forcing: Guo et al. (2002) Phys. Rev. E 65, 046308 |
| `womersley_alpha5` | Womersley (1955) analytic phasor | J. Physiol. 127:553, doi:10.1113/jphysiol.1955.sp005276; Sexl (1930) |
| `two_component_sc_layered_poiseuille` | exact layered Poiseuille | Shan & Chen (1993) PRE 47:1815; Martys & Chen (1996) PRE 53:743; Kupershtokh (2004) EDM |
| `poiseuille_2d_H16_bitwise` | bitwise reference data | joconnor22/LIFE RefData pattern (oss_inventory) |
| `lid_cavity_re100_n33_bitwise` | bitwise reference data | joconnor22/LIFE RefData pattern (oss_inventory) |
| `lid_cavity_re100_n65` | Ghia et al. (1982) JCP 48:387 | **known diverging defect** — see §6 |

## 2. Method and implementation

* **Registry with fail-closed semantics** — `src/tensorlbm/verification/xval/registry.py`:
  a non-finite metric is an explicit failure with a recorded reason (regression
  for the NaN-passes-gate defect); thresholds are checked per metric; the final
  distribution is SHA-256 hashed for bitwise reproducibility.
* **Concrete cases** — `src/tensorlbm/verification/xval/cases.py`: each case
  declares `run_fn`, `reference_fn`, thresholds, parameter table, category and
  `external_anchor`.
* **Test gate** — `tests/test_xval_assert_gate.py` (10 tests): structural
  contract (every case anchored, every threshold ≤ 15 %), assertion semantics
  (NaN/±inf must fail), a real analytic-anchor run (Poiseuille < 2 %), and a
  strict-xfail health arm for the diverging cavity.
* **Entry** — `benchmarks/cross_validation/xval_machine_assertion_gate/xval_history/XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS/run_xval.py` (this
  directory): executes the cases, writes `results.json` / `kpi.csv` /
  `sensitivity.json` / `provenance.json` + figures, exits 0 iff all pass.
* **CI** — `.github/workflows/ci.yml` step "Run anchor xval gate" runs the
  entry on every push/PR; `make xval-gate` is the local equivalent.

Two vacuous-pass defects were found and fixed by the gate in this round
(`src/tensorlbm/verification/xval/cases.py`):

* `womersley_alpha5` — the wrapper called `evaluate_case(result, cfg)` and read
  top-level keys that never exist in its output, silently reporting **0.0 %**
  errors. Fixed to read `result["metrics"]` (percent → fraction).
* `two_component_sc_layered_poiseuille` — the reference returned an empty
  scalar dict, so the registry computed **zero metrics** and the case passed
  vacuously. Fixed to return 0.0 per declared key (the reported scalars are
  already errors, so the registry reports the error itself).

## 3. Parameter table

| case | H / n | τ | ν=(τ−½)/3 | Re or α | forcing / BC | steps |
|---|---|---|---|---|---|---|
| poiseuille_2d_H16 | H=16 | 0.8 | 0.1 | — (Steady, g=1e-5) | Guo body force / no-slip BB | 5000 (last ¼ window-averaged) |
| womersley_alpha5 | H=59, nx=8 | 0.8 | 0.1 | α=5, u_peak=0.03 | Guo a(t)=a₀cos(ωt) / half-way BB | 4 measured periods, 64 phase bins |
| two_component_sc_layered_poiseuille | ny=24, nx=1 | τ_a=0.8, τ_b=1.0 | 0.1 / 0.167 | ν ratio 1.67, G=2.5, g_x=5e-5 | EDM / no-slip BB | 3000 |
| poiseuille_2d_H16_bitwise | H=16 | 0.8 | 0.1 | — | Guo / no-slip BB | 5000 |
| lid_cavity_re100_n33_bitwise | n=33 | 0.8 | 0.1 | Re=100, u_lid=0.1 | Zou-He lid / BB walls | 10000 |
| lid_cavity_re100_n65 (all mode) | n=65 | 0.8 | 0.1 | Re=100, u_lid=0.1 | Zou-He lid / BB walls | 10000 |

Dimensionless groups: Poiseuille — steady, force-driven (no Re; ν=0.1 lattice
units, g=1e-5); Womersley — α = a·√(ω/ν) = 5 (Womersley number), Ma ≈ 3e-2
(incompressible limit); cavity — Re = u_lid·n/ν = 100.

## 4. Reference vs measured (machine-judged)

Numbers below are injected from `artifacts/kpi.csv` / `artifacts/results.json`
(zero hand-copy); the gate re-derives them on every run.

| case | metric | ref | got | rel_err | threshold | verdict |
|---|---|---|---|---|---|---|
| poiseuille_2d_H16 | eps_inf | 0.0 | 0.003607843111901292 | 0.0036078431 | 0.02 | PASS |
| poiseuille_2d_H16 | eps_L2 | 0.0 | 0.004920911776990592 | 0.0049209118 | 0.02 | PASS |
| poiseuille_2d_H16 | mass_drift | 0.0 | 3.0808688933348094e-13 | 3.0808689e-13 | 1e-08 | PASS |
| womersley_alpha5 | amplitude_rel_pct | 0.0 | 0.0003862871004502999 | 0.0003862871 | 0.15 | PASS |
| womersley_alpha5 | phase_rel_pct | 0.0 | 0.0008713895701648167 | 0.00087138957 | 0.15 | PASS |
| two_component_sc_layered_poiseuille | eps_inf | 0.0 | 0.09970136054860455 | 0.099701361 | 0.15 | PASS |
| two_component_sc_layered_poiseuille | eps_l2_rel | 0.0 | 0.07919596850584418 | 0.079195969 | 0.15 | PASS |
| two_component_sc_layered_poiseuille | u_peak_err | 0.0 | 0.041133956013767084 | 0.041133956 | 0.15 | PASS |
| two_component_sc_layered_poiseuille | Q_err | 0.0 | 0.030576594925939324 | 0.030576595 | 0.15 | PASS |
| poiseuille_2d_H16_bitwise | eps_inf | 0.0 | 0.003607843111901292 | 0.0036078431 | 0.02 | PASS |
| poiseuille_2d_H16_bitwise | eps_L2 | 0.0 | 0.004920911776990592 | 0.0049209118 | 0.02 | PASS |
| poiseuille_2d_H16_bitwise | mass_drift | 0.0 | 3.0808688933348094e-13 | 3.0808689e-13 | 1e-08 | PASS |
| lid_cavity_re100_n33_bitwise | l2_u | 0.0 | 0.024736057291973465 | 0.024736057 | 0.15 | PASS |
| lid_cavity_re100_n33_bitwise | l2_v | 0.0 | 0.058742409375683584 | 0.058742409 | 0.15 | PASS |

Per-criterion verdict (owner standard 15 %; case-declared gates are tighter):

| criterion | value | limit | verdict |
|---|---|---|---|
| poiseuille_2d_H16 eps_inf < 2% (case gate) | 0.00360784 | 0.02 | PASS |
| poiseuille_2d_H16 eps_L2 < 2% (case gate) | 0.00492091 | 0.02 | PASS |
| poiseuille_2d_H16 mass_drift < 1e-8 (conservation) | 3.08087e-13 | 1e-08 | PASS |
| womersley_alpha5 amplitude < 15% (owner) | 0.000386287 | 0.15 | PASS |
| womersley_alpha5 phase < 15% (owner) | 0.00087139 | 0.15 | PASS |
| two_component eps_inf < 15% (owner) | 0.0997014 | 0.15 | PASS |
| two_component eps_l2_rel < 15% (owner) | 0.079196 | 0.15 | PASS |
| two_component u_peak_err < 15% (owner) | 0.041134 | 0.15 | PASS |
| two_component Q_err < 15% (owner) | 0.0305766 | 0.15 | PASS |
| poiseuille_2d_H16_bitwise eps_inf < 2% (case gate) | 0.00360784 | 0.02 | PASS |
| lid_cavity_re100_n33_bitwise l2_u < 15% (owner) | 0.0247361 | 0.15 | PASS |
| lid_cavity_re100_n33_bitwise l2_v < 15% (owner) | 0.0587424 | 0.15 | PASS |

## 5. Convergence / parameter sensitivity

Poiseuille at two resolutions (same code path, H=16 → H=32, 5000 steps each;
`artifacts/sensitivity.json`):

| resolution | eps_inf | eps_L2 | mass_drift |
|---|---|---|---|
| H=16 | 0.00360784 | 0.00492091 | 3.08e-13 |
| H=32 | 0.000898845 | 0.00122188 | 2.8e-13 |
| not-worse-on-refinement | True | True | — |

Womersley second point (independent re-verification, m16323 case pool
`CASE-LBM-WOMERSLEY-PULSATILE`, auditor re-run 2026-11-12): channel H=59
amplitude err 0.039 %, phase err 0.087 %; pipe R=10.5 → R=16.5 amplitude err
0.054 % → 0.072 % (both ≪ 15 %; non-monotone, honestly recorded there).

## 6. Failure modes, artifacts, reproduction

* **Known defect (honest FAIL, pinned)**: `lid_cavity_re100_n65` — the shipped
  `CavitySolver` diverges (NaN) within ~40 steps at n=65 (BGK and RLBM), so the
  Ghia (1982) accuracy claim is unverifiable. Pinned by strict-xfail
  `tests/test_xval_assert_gate.py::test_lid_cavity_re100_state_stays_finite`:
  the moment the solver is repaired the test turns red (unexpected pass) and
  forces a real error measurement. `--cases all` therefore exits 1 until then.
* **Vacuous-pass defects fixed this round**: see §2 (Womersley fake 0.0 %,
  two-component zero-metric pass).
* **Artifacts** (committed under `artifacts/`): `results.json` (per-case ref vs
  got + state hashes), `kpi.csv`, `sensitivity.json`, `provenance.json`
  (git sha, versions, sha256 of results.json), `figures/*.png`.
* **Reproduction**:

```bash
PYTHONPATH=src python3 benchmarks/cross_validation/xval_machine_assertion_gate/xval_history/XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS/run_xval.py \
    --cases fast --out benchmarks/cross_validation/xval_machine_assertion_gate/xval_history/XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS/artifacts
# exit 0 iff all 5 cases pass; ~2.5 min single-threaded
make xval-gate   # equivalent
```
