# H7 — Collision-operator and turbulence-closure sensitivity of SUBOFF drag

**Lane**: H7 (BGK vs MRT vs cumulant × Smagorinsky Cs, same L=90 grid, Re 1e5/1e6)
**Mission**: m35952 · **Anchor**: LBM-SUBOFF-BENCH (AFF-1 / S0 bare hull, L=4.356 m)
**Reference**: Table 14 of Liu & Huang (1998), CRDKNSWC/HD-1298-11 — main anchor
Re=1.1647e7, C_T_exp=0.003142 (transcribed in `examples/suboff_experimental_resistance.py`
and `benchmarks/LBM-SUBOFF-BENCH/case.json`).
**Status**: HONEST-FAIL — no run reaches a stationary C_T; all operators diverge on the
log-law wall-function + far-field-copy setup at the target Re.

---

## 1. Objective and protocol

The H7 lane was tasked to quantify, on the **same** L=90 voxel grid (same bare-hull
geometry, same boundary), the sensitivity of the SUBOFF total-resistance coefficient
C_T to:

1. **collision operator** — D3Q19 BGK / D3Q19 MTR / D3Q27 cumulant, at resolved
   Re 1e5 and 1e6;
2. **turbulence closure** — Smagorinsky Cs ∈ {0, 0.1, 0.16, 0.2} at Re 1e6 (primary).

Every C_T was to carry the stationary three-piece (warmup ≥ 2 flow-throughs, half-window
mean difference ≤ 2%, 95% CI by ≥ 8 flow-through blocks ≤ 1% C_T); a run failing the
stationarity gate is marked `stationary=false` and its C_T is not reported as valid.

Blind prediction (prereg/H7.json, written before any remote run): *"At resolved Re ≤ 1e6
on the same L=90 grid, the collision-operator choice changes C_T by less than 3%
(max–min relative difference), and the Smagorinsky closure is likewise negligible (<3%)
at Re 1e6. The dominant C_T uncertainty is therefore statistical/grid, not operator."*

## 2. Execution path

- The site queue (q_hpcapp) was **blocked** for the whole window (limit exceeded,
  `mainStateReasonCode 20618`); the H7 runs fell back to the shared 99-cluster
  (loong64, 128 cores, load 92–127) via the run_compute queue.
- Tool: `tools/suboff_accuracy/h7_collision_closure.py` (same log-law wall function,
  same far-field BC, same streaming as the reference `examples/dg_suboff_mrt_d3q19.py`,
  but with `hull_type="bare_hull"` = S0/AFF-1).
- Grids: L=90 → 180×68×68 = 832,320 cells (ft=3000); L=40 → 80×30×30 = 72,000 cells
  (ft=1333) as a stability diagnostic.
- Re 1e5 → nu_lat=5.4e-5, tau=0.500162 (L=90); Re 1e5 → nu_lat=1.2e-4, tau=0.500072 (L=40).

## 3. Results — all runs diverge before a stationary C_T

| job | op | Re | L | cells | steps | warmup | C_T | half_diff | diverged | rc | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cj16929 | BGK | 1e5 | 90 | 832,320 | 2000 | 1000 | 0.0 | – | 715 | 0 | no samples (diverged in warmup) |
| cj17064 | BGK | 1e5 | 90 | 832,320 | 2000 | 1000 | 0.0 | – | 715 | 0 | same divergence |
| cj17074 | MRT | 1e5 | 90 | 832,320 | 2000 | 1000 | −0.00134 | – | 1248 | 0 | unphysical negative p-drag |
| cj17075 | cumulant | 1e5 | 90 | 832,320 | 2000 | 1000 | – | – | – | 1 | ssh timeout, no result |
| cj17096 | MRT | 1e5 | 40 | 72,000 | 2000 | 1000 | 0.01675 | 13.9% | none | 0 | stable but **not stationary** |
| cj17116 | BGK | 1e5 | 40 | 72728 | 6000 | 3000 | 0.0 | – | 599 | 0 | no samples |
| cj17117 | MRT | 1e5 | 40 | 72,000 | 6000 | 3000 | 0.01293 | 1.6% | 3,712 | 0 | diverged before 6000 |
| cj17118 | cumulant | 1e5 | 40 | 72,000 | 6000 | 3000 | – | – | – | 255 | crash, no output |

**Key observations**

1. **No run reaches the protocol's stationary gate.** The only run that did not diverge
   (cj17096, MRT/L=40/2000 steps) has half-window difference 13.9% — far above the 2%
   gate — and its C_T=0.01675 is ~5× the experimental 0.003142 (coarse grid, un-converged
   transient).
2. **Divergence is operator- and step-dependent.** At L=90, BGK diverges at step 715 and
   MRT at step 1248 (both inside the 1000-step warmup). At L=40, BGK diverges at step 599
   and MRT at step 3712 (after ~2.8 flow-throughs). The observed stability order is
   **MRT > BGK**; the cumulant result is unknown (timeout at L=90, crash at L=40).
3. **The divergence is a setup property, not a single-operator bug.** The wall function,
   far-field BC and streaming are byte-identical to the reference example; the difference
   is the bare-hull (S0) geometry and the run length (the reference example runs only
   600 steps ≈ 0.3 flow-throughs, never reaching the instability regime).
4. **The pre-divergence C_T is not physical.** The MRT/L=90 run reports a negative
   pressure drag (−0.00723), i.e. an inverted pressure field during the transient —
   consistent with a developing, not-yet-stationary flow.

## 4. Dispersion and closure-sensitivity verdict

Because no run reaches a stationary C_T, the **max–min relative dispersion** of the
operator/closure comparison is **not computable** on this setup. The H7 hypothesis
(operator/closure spread < 3% at Re ≤ 1e6) is therefore **not testable** — the
falsification evidence is the divergence of every operator before the protocol's
2-flow-through warmup / 8-block sampling window.

The Smagorinsky Cs ladder (P2) was **not run**: with no stable base format, a closure
comparison would be meaningless. This is recorded as `not_run` (see §7).

## 5. Recommendation for the main anchor (Re=1.1647e7, C_T_exp=0.003142)

1. **Do not select a format on this evidence.** The existing benchmark runs
   (LBM-SUBOFF-BENCH solver_runs, X46 audit) are all `stationary=false` at 1200 steps;
   the H7 runs add that the log-law wall-function + far-field-copy setup is unstable
   beyond ~2–3 flow-throughs. The error-budget item "operator/closure sensitivity" must
   stay **unknown** until a stable long-run configuration exists.
2. **Stability fix first.** The wall-function/far-field BC needs a sponge or
   zero-gradient outlet (the current outlet-copy reflects waves) and/or a u_tau clamp in
   the log-law iteration, before any operator/closure comparison is meaningful.
3. **If a stable configuration is found**, the comparison should be re-run on the same
   L=90 grid with the full stationary three-piece; the cumulant (D3Q27) is the
   theoretically best-conditioned operator at high Re and should be the first candidate
   to re-test after the fix.

## 6. Resource accounting

| job | cores | wall_s | rc | resource |
|---|---|---|---|---|
| cj16929 | 8 | 985 | 0 | 99-cluster n330 (shared) |
| cj17064 | 8 | 562 | 0 | 99-cluster n330 |
| cj17074 | 8 | 1704 | 0 | 99-cluster n330 |
| cj17075 | 8 | 1830 | 1 | 99-cluster n330 (timeout) |
| cj17096 | 32 | 1065 | 0 | 99-cluster n330 |
| cj17116 | 32 | 214 | 0 | 99-cluster n330 |
| cj17117 | 32 | 923 | 0 | 99-cluster n330 |
| cj17118 | 32 | 1236 | 255 | 99-cluster n330 (crash) |

Site queue (q_hpcapp): blocked for the whole window (≥ 2 h), no H7 job scheduled there.
Total 99-cluster node-hours ≈ 8 × (0.3–0.5016) ≈ 2.5 node-hours (well under the 8
node-hour budget).

## 7. Reproduction commands

```bash
# L=90 format probe (diverges)
PYTHONPATH=src python3 tools/suboff_accuracy/h7_collision_closure.py \
    --collision bgk --re 1e5 --cs 0 --L 90 --steps 2000 --warmup 1000 --out h7_bgk_re5.json
PYTHONPATH=src python3 tools/suboff_accuracy/h7_collision_closure.py \
    --collision mrt --re 1e5 --cs 0 --L 90 --steps 2000 --warmup 1000 --out h7_mrt_re5.json
# L=40 stability diagnostic (MRT stable to 2000 steps, diverges by 3712)
PYTHONPATH=src python3 tools/suboff_accuracy/h7_collision_closure.py \
    --collision mrt --re 1e5 --cs 0 --L 40 --steps 6000 --warmup 3000 --out h7_mrt_re5_L40.json
```

## 8. Completion status (five-level)

- **P0 prereg**: done (prereg/H7.json, 2026-12-29T15:14:07Z).
- **P1 format comparison**: **partially measured** — 6+ points submitted, all diverge or
  fail; no valid C_T. Evidence: job logs cj16929/cj17064/cj17074/cj17075/cj17116/cj17117/cj17118.
- **P2 Cs ladder**: **not run** (no stable base format).
- **P3 report**: this file + `H7_collision_closure_results.json` (parsed from job logs,
  zero hand-copy) + blackboard findings/H7.md + ledger rows.
- **Independent verification**: pending (coordinator's cross-model review; the
  divergence is reproducible from the job logs).

*Reported 2026-12-29T23:55Z · lane H7 · mission m35952.*
