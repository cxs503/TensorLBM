# Lee-model phase-change verification, m7466

The [published report](../../../docs/phase_change_lee.md) records separate planar Stefan and
two-dimensional bubble-growth outcomes. The planar anchors were close to the
analytic references. The bubble cases failed interface saturation and the
independent energy-balance check was unavailable. See the original report for
the per-case results and the original acceptance criteria.

The commands use the current checkout's canonical package and the same
repository-relative input and output paths used by the original tools.
From the repository root, check progress, run pending cases in chunks, then
assemble the completed campaign before rendering.

```bash
PYTHONPATH=src python development/verification/m7466_lee_stefan/run_phase_change_lee.py --status
PYTHONPATH=src python development/verification/m7466_lee_stefan/run_phase_change_lee.py --budget 90
PYTHONPATH=src python development/verification/m7466_lee_stefan/run_phase_change_lee.py --assemble
PYTHONPATH=src python development/verification/m7466_lee_stefan/report_phase_change_lee.py
```

The renderer requires `artifacts/phase_change_lee/campaign.json`. The
original JSON, per-task results and figures were absent from the inspected
main tree. The renderer writes figures and a Markdown summary under
`artifacts/phase_change_lee/` and a payload to `/tmp/report.json`.

The [migration ledger](../../../docs/architecture/migrations/m7466-lee-stefan-toolchain-2026-12-13.json) records the original revisions,
checksums and missing output paths.
