# X314 — Audit of the X277 fast-path GEMM equivalence claim (executes the X306 prereg plan)

Date: 2026-12-31 (UTC). Lane X314, kind=audit, target=X277 (via X306's unexecuted prereg).
Prereg: `prereg/X314.json` (written before any run). Evidence: `X314_x277_audit.json` (this directory),
reproducible via `python3 tools/suboff_accuracy/x314_x277_audit.py` (`--check` = deterministic rerun).

## 1. What was audited

X277 (`tools/suboff_accuracy/x277_fastpath_gemm.py`, `docs/suboff_accuracy/X277_fastpath_gemm_results.json`)
claimed the production SUBOFF fast path is equivalent (≤1e-6) to a version "wrapped" through
`gemm_step._mm`, with force relative error 0.0 and `equiv_passed: true`.
X306 preregistered (2026-12-31T17:31Z) the audit that this claim is a tautology, but **never executed it**
(no X306 ledger line, no X306 findings file). This lane executes that plan.

## 2. Static checks (S1–S4)

| # | Check | Result |
|---|---|---|
| S1 | Runtime key dump of `run_suboff_fast` return dict | **no `fx` key**; `fx_last`/`fx_mean_tail` present |
| S2 | Verbatim rerun of the committed X277 script (copy in /tmp, worktree `src` on PYTHONPATH) | `force_orig = 0.0`, `force_wrap = 0.0`, rc=0 — **tautology reproduced** |
| S3 | Committed X277 JSON vs S2 rerun | committed `0.3138871 / 0.3138871` is **not reproducible** from the committed script (which yields 0.0/0.0) |
| S4 | Source grep | fast-path `step()` contains **2** `gs._mm_out` calls and **0** direct `torch.mm` calls (current main already routes through the dispatcher); dispatcher default backend = `torch` (== X277's "wrapped" env value) |

All four match X306's preregistered defect description.

## 3. Proper equivalence rerun (X306 plan, container micro case)

Config: L=12, Re=1000, u_in=0.06, eps=0.5, rho0=1.0, P=1, steps=50 (E2) / 10 (E1), seeded inputs (E1).

| Exp | Comparison | Max relative diff | Provenance |
|---|---|---|---|
| E1 | kernel-level `gs._mm_out` on real `ker.M`/`ker.P`, fp32 & fp64, backend torch vs smallk | **0.0** (all 4 rows) | per-backend dispatch counts recorded; smallk dispatched in-process |
| E2 | full-path `run_suboff_fast`, `TENSORLBM_GEMM_MM=torch` vs `smallk`, correct keys `fx_last`/`fx_mean_tail` | **0.0** (fx_last = fx_mean_tail = 0.3138871192932129 in both arms) | worker runs in a spawned process (parent spy structurally 0); see E2b |
| E2b | fresh-process probe (same process model as the worker): `TENSORLBM_GEMM_MM=smallk`, spy on `gs._mm_backend` around `gs._mm_out(ker.M, X, out)` | — | **smallk dispatch = 1**, `build_info.available = true`, `last_error = null` |

E2b closes the provenance gap: in a fresh process (identical to the spawned worker), the smallk backend
is actually dispatched on the production collision matrix and the kernel is available — the smallk arm of
E2 is not a silent torch fallback.

## 4. Verdict

1. **X277's equivalence claim is a tautology** (all of S1–S4 hold): it compared a missing key against
   itself (0.0 vs 0.0) with both arms on the identical code path (env "wrap" == dispatcher default, and
   current main's `step()` already goes through `gs._mm_out`).
2. **The committed X277 results JSON (0.3138871) is not reproducible from the committed script** —
   data-integrity defect; the JSON must not be cited as evidence. (The 0.3138871 value equals the true
   `fx_last` of the micro case, so the JSON was evidently produced by a different/earlier script version
   or edited; both original files are retained in-repo.)
3. **The proper equivalence holds exactly**: kernel-level and full-path torch-vs-smallk max relative
   difference = 0.0 ≤ 1e-6, with smallk provenance established (reproduces X245's 0.0 baseline).
   SP1 may cite the Q2 fast-path GEMM equivalence from `X314_x277_audit.json` instead of the X277 JSON.

## 5. Scope limits

- Equivalence audit only: **no C_T is claimed** (50-step micro runs, not a resistance result); the
  stationarity three-piece set is therefore not applicable and no `C_T`/`stationary` values are reported.
- E2 provenance rests on env inheritance by the spawned worker plus the E2b fresh-process probe; a
  direct in-worker dispatch counter would be stronger but requires modifying the production file
  (out of scope for this lane).
- Determinism: `--check` rerun reproduced E1/E2/S2 numbers bit-identically (CHECK PASS).
