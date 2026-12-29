# X03 adversarial review

## Review identity and independence

- Reviewed commit: `bfedc6782` (full identity is bound in `X03_multilevel_amr_contract.json`).
- Reviewed artifacts and SHA-256:
  - `tools/suboff_accuracy/x03_multilevel_amr_contract.py`: `616d6d28316355ec02c5477faf679c8af477419af99a25175a0e678c4392a0ee`
  - `tools/suboff_accuracy/x03_multilevel_amr_contract_test.py`: `8e7d731423ce5eaa51528f1e148519122eb8de3e315864a6515f80a167174089`
  - `docs/suboff_accuracy/X03_multilevel_amr_contract.json`: `fe58a9b076edeee448a2ba1b11837fcdb78c906147cf00108038090d26e5a63e`
  - `docs/suboff_accuracy/X03_multilevel_amr_contract.md`: `669ebdf2ed2a4ae18933f0750cc3186036f39fb18f1503a81c3ed3fcceeafc5e`
- Independence limitation: this is an adversarial self-review by the implementer. No second reviewer or different model has reproduced the work. It cannot be treated as independent approval.

## Scope and checks performed

- Reconstructed the execution path from CLI arguments through schedule-chain construction, deterministic face-state generation, directional coarse/fine exchange, temporal reflux, transfer-cycle stability, aggregation, and JSON/Markdown serialization.
- Checked all four levels and all six faces per level; the unit suite reports 22 passed.
- Checked exact coarse ownership partitioning, strict interior coverage, two fine substeps, and chain continuity.
- Checked nonuniform positive populations rather than uniform equilibrium alone.
- Checked directional packet mass/momentum conservation with the 1/8 fine-face area-time weighting.
- Checked that non-crossing populations are retained exactly.
- Checked that reflux-corrected coarse flux equals the sum of corrected fine fluxes and that owner corrections sum to zero.
- Checked 64-cycle positivity, finiteness, and L1 nonexpansiveness.
- Ran the three existing fixed-nested D3Q27 test modules together with the new suite: 33 passed.
- Ran strict site-information scans on every repository artifact; each returned `[]`.

## Severity-ranked findings

### Blocking correctness or security findings

None found in the exercised path.

### Non-blocking findings

1. **Medium — self-review is not independent.** Evidence: this report's independence limitation. Remediation: have a separate reviewer rerun the 22 tests and inspect the directional masks and area-time weighting.
2. **Medium — stability scope is transfer-level only.** Evidence: `scope.cfd_stability_claim=false` and `scope.suboff_ct_claim=false` in the result JSON. Remediation: do not cite this contract as CFD stability, grid convergence, or SUBOFF accuracy evidence.
3. **Low — geometry family is intentionally narrow.** Evidence: `build_schedule_chain` accepts one cubic root extent and centrally placed patches. Remediation: add arbitrary rectangular or off-centre chains only if a downstream solver needs them.
4. **Low — the exchange metric is a moment/retention contract, not a full-population round trip.** Evidence: `exchange_contract_max_abs` aggregates directional packet moment errors and exact non-crossing retention. Remediation: retain the precise metric name in downstream reports; the earlier ambiguous `roundtrip_max_abs` name was removed before final evidence generation.

## Checks not run

- Any flow-solver step, field solution, C_T calculation, or stationarity analysis.
- Dynamic refinement, wall models, collision kernels, or multi-node execution.
- Arbitrary non-cubic or off-centre patch layouts.
- Independent external review.

## Overstated-claim assessment

The result JSON and Markdown explicitly state that no solver is run and that no CFD stability or SUBOFF C_T claim is produced. The final metric name is `exchange_contract_max_abs`, not a full-population round-trip claim. No overstated physical-validation claim was found.

## Disposition

**Approve with notes** for use as a multi-level fixed-2:1 D3Q27 interface contract. The tests assert invariants and include a nonzero-mismatch negative control. CFD validation and independent review remain pending.
