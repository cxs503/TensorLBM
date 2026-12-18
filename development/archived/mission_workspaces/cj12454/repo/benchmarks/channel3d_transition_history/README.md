# Re_tau 180 channel DNS box and transition history

Re_tau 180 channel transition, population-health and DNS-profile comparisons, with small-box and full-box rejection retained separately. Momentum-balance recovery or numerical stability is not DNS physical acceptance.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

Related registry IDs (not aliases): `benchmarks/pending/channel_turb_3d`, `benchmarks/pending/channel_turb_re180`.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [channel3d-fullbox-crosses-smallbox-transition-failure-r1.json](../../docs/evidence/channel3d-fullbox-crosses-smallbox-transition-failure-r1.json) | results | full_dns_box_crosses_small_box_failure_window | false |
| [channel3d-fullbox-transition-momentum-balance-r1.json](../../docs/evidence/channel3d-fullbox-transition-momentum-balance-r1.json) | results | transition_stable_momentum_balance_recovered | false |
| [channel3d-retau180-cumulant-coherent-smallbox-rejected-r2.json](../../docs/evidence/channel3d-retau180-cumulant-coherent-smallbox-rejected-r2.json) | results | rejected | false |
| [channel3d-retau180-cumulant-spectral-smallbox-rejected-r3.json](../../docs/evidence/channel3d-retau180-cumulant-spectral-smallbox-rejected-r3.json) | results | rejected_population_health_after_transition | false |
| [channel3d-retau180-fullbox-dns-rejected-r1.json](../../docs/evidence/channel3d-retau180-fullbox-dns-rejected-r1.json) | results | numerically_admitted_dns_rejected | false |
| [channel3d-retau180-natural-kbc-weak-perturbation-rejected-r1.json](../../docs/evidence/channel3d-retau180-natural-kbc-weak-perturbation-rejected-r1.json) | results | relaminarized_reference_rejected | false |

Original blob and SHA-256: [migration/ownership ledger](../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

## Compare a new channel run with the tracked DNS references

From the repository root, set `channel_result` to the JSON produced by
`examples/wall_resolved_channel3d_validate.py` and run:

```bash
python benchmarks/channel3d_transition_history/tools/assess_wall_resolved_channel3d_dns.py \
  "$channel_result" src/tensorlbm/data/mkm1999/chan180.means \
  --dns-reynolds-stress src/tensorlbm/data/mkm1999/chan180.reystress \
  --output runs/channel3d/dns-assessment.json
```

The [placement ledger](../../docs/architecture/migrations/channel3d-dns-assessor-placement-2026-12-13.json)
records the original tool hash, launchers and short CPU compatibility run.
