# W84 SUBOFF anchor provenance audit

The [original binding record](dtrc_anchor_binding.json) traces the manuscript's
quoted coefficient to an internal LBM result for a hull with a sail at
Re = 1,000. The DTRC value is a secondary transcription for a bare hull at
Re ≈ 1.16 × 10⁷. The two values describe different configurations and flow
regimes. The primary DTRC document remains unavailable in the audit evidence.

From the checkout root, rebuild the JSON and figures separately from the
tracked record:

```bash
python development/audit/m32173/build_anchor_binding.py
python development/audit/m32173/make_figs.py --input outputs/suboff-m32173/dtrc_anchor_binding.json
```

The figure script uses NumPy and Matplotlib. The publisher is frozen mission
source. It depends on the original execution environment, service access and
figure files. The offline reproduction does not invoke it.

See the [migration ledger](../../../docs/architecture/migrations/m32173-papers-root-retirement-2026-12-14.json)
for original hashes, input paths and verification results.
