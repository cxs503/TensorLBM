# X313 — Fail-closed SUBOFF reference gate (Q6 / X52 defect-fix proposal)

task_key: `theme-suboff-1231-1950-06` · scenario: `suboff` · serves: `pending-card`
(SUBOFF 主锚 C_T 相对实验偏差) · kind: `audit` (fix proposal, new files only)

## 1. Defect (X52)

The wall-model LES runner dataclass
(`src/tensorlbm/suboff_wallmodel_les_runner.py`) defaults to

```
ct_reference: float = 0.003667   # FULL_HULL_REFERENCE_CT, AFF-8 anchor-1
```

`0.003667` is the **fully-appended hull (AFF-8)** anchor-1 value. The SUBOFF
bare-hull benchmark (S0 / AFF-1, Liu & Huang 1998 Table 14 configuration 1)
requires the per-anchor bare-hull reference (primary anchor `0.0031420662705313055`).
The two families differ by **16.4%** and must not be mixed (protocol red line).

The in-repo `validate()` guard already rejects the *exact* AFF-8 value for a
`BARE_HULL` configuration (fail-closed). **Gap:** it only *rejects the AFF-8
value*; it does not *affirm* the correct per-anchor AFF-1 value. A bare-hull
artifact carrying a wrong-but-not-AFF-8 reference (e.g. `0.0035`) passes
`validate()` and silently shifts every reported deviation by an unbounded
amount. Any new artifact that constructs the config without explicitly setting
`ct_reference` inherits the AFF-8 default.

## 2. Fix proposal (minimal, new files only — runner untouched)

`tools/suboff_accuracy/x313_ref_gate.py` adds a **fail-closed affirmative gate**:
a bare-hull `ct_reference` passes **only** if it matches one of the frozen
per-anchor AFF-1 reference values, computed at run time (zero hand-copy) from
the in-repo Table 14 configuration-1 registry
(`tensorlbm.suboff_reference_data.get_tow_tank_resistance_points("bare_hull")`)
and the locked geometry/assumptions
(`benchmarks/pending/suboff_highre_resistance/refs_lock.json`), using the same
formula the runner uses: `C_T = RT_N / (0.5·rho·V_mps²·WSA_m2)`.

Decision table (all fail-closed):

| input `ct_reference` | verdict | reason |
|---|---|---|
| `0.003667` (AFF-8 default) | VIOLATION | inherited AFF-8 default (the X52 defect) |
| a frozen AFF-1 per-anchor value | PASS | matches Table 14 config-1 at `<speed>` kn |
| wrong-but-not-AFF-8 (e.g. `0.0035`) | VIOLATION | not a legitimate AFF-1 reference (gap the runner guard misses) |
| `None` / non-numeric / `nan` / `≤0` | VIOLATION | fail-closed malformed |

CLI: `python3 tools/suboff_accuracy/x313_ref_gate.py --artifact <verdict.json>`
→ JSON report, exit 0 = all legitimate AFF-1, exit 1 = ≥1 violation.

Suggested (not applied) runner hardening for a future merge decision: make the
dataclass default `ct_reference: float | None = None` and have `validate()`
require an explicit per-anchor AFF-1 value for `BARE_HULL` (fail-closed on
`None`), so the inherited-default path cannot exist. This proposal ships the
gate + counterexample tests only; it does **not** modify the runner.

## 3. Evidence (container, zero remote compute)

Frozen AFF-1 per-anchor references (computed at run time, zero hand-copy):

| speed (kn) | C_T (frozen AFF-1) |
|---|---|
| 5.92 | 0.0031420662705313055 |
| 10.00 | 0.0030515568154928377 |
| 11.84 | 0.002991973287928694 |
| 13.92 | 0.002935800942613005 |
| 16.00 | 0.002839277854784622 |
| 17.99 | 0.0027134246929704847 |

Test run: `PYTHONPATH=$PWD/src python3 -m pytest tests/test_x313_ref_gate.py -v`
→ **7 passed, 0 failed** (0.39 s). Counterexamples:
- (a) AFF-8 default `0.003667` → VIOLATION (inherited default) ✔
- (b) all six frozen AFF-1 values → PASS ✔
- (c) wrong-but-not-AFF-8 `0.0035` → VIOLATION (gap closed) ✔
- (d) `None`/`"0.0031"`/`"nan"`/`0.0`/`-1.0` → all rejected (fail-closed) ✔
- (e) real `benchmarks/LBM-SUBOFF-BENCH/verdict.json` → 3/3 anchors match
  frozen AFF-1 (A1@5.92, A3@11.84, A5@16.0 kn), `overall_pass=true`, RC=0 ✔
- (e2) synthetic AFF-8-inheriting verdict → caught, `n_violation=1` ✔

## 4. 偏差口径 (no self-approval)

This is a **gate/tooling** deliverable, not a solver run: it moves the
engineering metric "SUBOFF 主锚 C_T 相对实验偏差" by making reference-mixing
machine-detectable at the artifact layer. The archived verdict already uses
per-anchor AFF-1 references (the defect was worked around, not fixed at the
source), so the gate passes it — recorded as "defect already worked around in
the archived artifact; source default still a footgun". **待独立复核** by a
separate verification ticket; the runner hardening diff is a proposal, not
applied. No accuracy claim is made; no tolerance was relaxed.
