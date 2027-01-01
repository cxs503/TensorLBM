# X340 findings — zero-shared independent verification of the X335 fast-path C_T normalisation repair (m37821)

## 2027-01-01T10:40Z — audit complete (kind=audit, target=X335/m37821; pending independent review)

- Prereg: `HYPOTHESES.jsonl` row appended (lane=X340, kind=audit, target=X335) before execution.
- Scope: zero-shared re-derivation + applicability probe + semantic repair check + X335 suite re-run + AD path + 8 new probes. **0 solver steps, 0 remote jobs, 0 GPU, 0 node-hours** (pure numeric identities, container-only).
- Tool: `tools/suboff_accuracy/x340_verify_x335.py`; evidence `docs/suboff_accuracy/X340_verify_x335.json` (all numbers computed by `build_evidence()`, zero hand-typed).

## Headline

The X335 repair **logic is verified correct** (normalisation identity, semantic repair, AD path all at rel ≤ 2.1e-16), but the two embedded "minimal diffs" are **not machine-applicable** (`git apply --check` → rc=128, "No valid patches in input"). The proposal therefore cannot be merged via the standard `git apply` path; the coordinator must apply the repair manually or regenerate a valid unified diff.

## Verification results (all from `X340_verify_x335.json`)

| item | result | gate | verdict |
|---|---|---|---|
| V1 identity: S_analytic/L² | 0.31576485088492634 | — | re-derived, matches X335 |
| V1 identity: S_pidl/L² | 0.3665802396254134 | — | re-derived, matches X335 |
| V1 correction ratio S_pidl/S_analytic | 1.1609279455838029 | rel ≤ 1e-12 | **PASS** (rel 1.9e-16) |
| V1 old-basis bias | −13.862009799658681 % | matches −13.862 % | **PASS** |
| V2 DIFF_SUBOFF_FAST_CPU applicability | git apply --check rc=128 | rc=0 | **FAIL** (not machine-applicable) |
| V2 DIFF_SUBOFF_AD applicability | git apply --check rc=128 | rc=0 | **FAIL** (not machine-applicable) |
| V3 repaired vs independent reference | max rel 2.09e-16 (8 rows, L=20/40/60/120 × ρ=1.0/1.225) | rel ≤ 1e-12 | **PASS** |
| V3 L-scaling invariance of bias | −13.862 % identical across L | — | **PASS** |
| V4 X335 11-case suite re-run | 11 passed, 1 warning, rc=0 | all pass | **PASS** |
| V5 AD dC_T/dfx | 1.0996227770416407 vs expected 1.0996227770416405 | rel ≤ 1e-12 | **PASS** (rel 2.0e-16) |
| V5 AD dC_T/dr_over_l (normalisation) | 0.0 (graph-unused) | = 0 | **PASS** |
| V5 force path graph-connected | true | — | **PASS** |
| V6 new probes (8) | 8/8 captured | ≥ 5 | **PASS** |

## Findings (severity-ranked)

- **MEDIUM X340-F1**: the two embedded "minimal diffs" (`DIFF_SUBOFF_FAST_CPU`, `DIFF_SUBOFF_AD`) are not valid unified diffs — their `@@ ... @@` hunk headers are descriptive text (not line-number-based) and contain a `...` placeholder line, so `git apply --check` rejects them ("No valid patches in input", rc=128). Consequence: the repair cannot be merged via the standard `git apply` path; the coordinator must apply it manually or regenerate a machine-applicable diff. The repair *logic* itself is unaffected (V1/V3/V5 pass).
- **INFO X340-N1**: the repair is verified on the analytic wetted-area basis (S_analytic/L² = 0.31576485088492634), which removes the systematic −13.862 % bias from every fast-path C_T output. This does not by itself bring any C_T within 3 % of the experimental anchor (C_T_exp = 0.003142); no physical-accuracy claim is made (0 solver steps).
- **INFO X340-N2**: the AD path is verified — the normalisation contributes zero gradient w.r.t. `r_over_l` (the area is a detached constant), and the force path stays graph-connected (dC_T/dfx = 1/(0.5 ρ u² S_analytic)).

## Disposition

**Approve the repair logic with notes.** The normalisation identity, semantic repair, and AD path are all verified correct at rel ≤ 2.1e-16. The blocking gap is X340-F1 (non-applicable diffs): before the repair is merged, the coordinator should either (a) apply the two-line denominator change manually to `suboff_fast_cpu.py` and `suboff_ad.py`, or (b) regenerate a machine-applicable unified diff. Independent review pending.

## Limits

- 0 solver steps: no physical C_T against the experimental anchor is evaluated; the audit is purely about the normalisation identity and the repair's applicability.
- The V2 probe runs `git apply --check` in the worktree root; it does not modify any file.
- Not run: remote production, main-anchor accuracy, grid/time convergence, independent external review.
