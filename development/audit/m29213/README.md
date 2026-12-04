# m29213 independent periodic-channel audit

The tools reproduce the historical m21756 Round 5 audit against its frozen
[delivery snapshot](evidence_snapshot/). The
[published audit](../../../docs/m29213/audit_m21756_xval_periodic_dpdx.md)
and [verdict data](../../../docs/m29213/verdict_evidence_m21756.json) preserve
the original scope and conclusions.

From the repository root, run the relocated reference check with a fresh output.

```bash
PYTHONPATH=src python development/audit/m29213/tools/audit_m29213_m21756.py \
  --mode ref --out outputs/m29213/reference_check.json
```

The historical verdict lists the full sequence. Substitute
`development/audit/m29213/tools/` for `scripts/` in its commands. Use a
disposable checkout for consolidation and report rendering because those
commands write into `docs/m29213/`. The
[migration record](../../../docs/architecture/migrations/m29213-audit-tools-2026-12-04.json)
preserves the original paths and fingerprints.
