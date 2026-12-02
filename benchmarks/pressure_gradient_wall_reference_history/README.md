# Pressure-gradient wall model reference and candidate history

Historical pressure-gradient ODE wall candidate A/B and channel/MKM reference rejection. Diagnostic comparisons and reference-flow qualification are distinct from current physical validation.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

Related registry IDs (not aliases): `benchmarks/pending/channel_turb_re180`, `campaign:flat_plate_wall_model_history`, `benchmarks/pending/suboff_hybrid`.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [pressure-gradient-ode-wall-candidate-ab-r1.json](../../docs/evidence/pressure-gradient-ode-wall-candidate-ab-r1.json) | results | diagnostic_only_rejected_for_production_force | false |
| [pressure-gradient-wall-channel-2d-reference-rejected-r1.json](../../docs/evidence/pressure-gradient-wall-channel-2d-reference-rejected-r1.json) | results | reference_flow_rejected | false |
| [pressure-gradient-wall-mkm-dns-rejected-r1.json](../../docs/evidence/pressure-gradient-wall-mkm-dns-rejected-r1.json) | results | candidate_models_rejected | false |

Original blob and SHA-256: [migration/ownership ledger](../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

## Case-local tools and actual path replay (2026-12-01)

- [Channel assessor](assess_pressure_gradient_wall_channel.py)
- [MKM DNS assessor](assess_pressure_gradient_wall_mkm_dns.py)
- [Original source bytes](../../development/verification/pressure-gradient-wall-reference-history/README.md)
- [MKM DNS replay](evidence/migration-replay-2026-12-01/mkm.json)
- [Channel path replay](evidence/migration-replay-2026-12-01/channel.json)

The packaged [MKM chan180 reference](../../src/tensorlbm/data/mkm1999/chan180.means)
matches the historical reference SHA-256 exactly. The two original candidate
model records are reproduced field-for-field on that independent input;
the candidate rejection remains unchanged. The original remote assessment
artifact itself has not been recovered.

The channel assessor replay uses the tracked 256x64 archived channel data:
[metadata](../pending/channel_turb_3d/runs/256x64/run_metadata.json) and
[profile](../pending/channel_turb_3d/runs/256x64/velocity_profile.csv).
This is a different archived run from the historical rejected 2D reference.
It only tests relocation and does not reconstruct the missing original 2D
assessment, validate the channel, or change an acceptance threshold.
