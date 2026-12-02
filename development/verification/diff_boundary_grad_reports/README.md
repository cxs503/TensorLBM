# Historical boundary-gradient report postprocessors

The historical numerical driver and offline report tools are archived together. Read the [published report](../../../docs/GAP-DIFFLBM-BOUNDARY-GRAD.md)
and [case index](../../../benchmarks/cross_validation/diff_boundary_grad/README.md).
The [ledger](../../../docs/architecture/migrations/diff-boundary-report-tools-handoff-2026-11-29.json) records the original files, exact path edits,
frozen audit bundle and actual before/after output hashes.

To reproduce the offline rendering using the tracked historical full input,
from the repository root:

```sh
repo="$PWD"
work="$(mktemp -d)"
mkdir -p "$work/artifacts/GAP-DIFFLBM-BOUNDARY-GRAD" "$work/docs"
cp "$repo/docs/board_audit/m20151/delivered_snapshot/artifacts/diff_boundary_grad_full.json" \
  "$work/artifacts/GAP-DIFFLBM-BOUNDARY-GRAD/"
cd "$work"
python "$repo/development/verification/diff_boundary_grad_reports/plot_gap_diff_boundary_grad.py" full
python "$repo/development/verification/diff_boundary_grad_reports/report_gap_diff_boundary_grad.py" full
```

The report helper writes the local `/tmp/report.json` payload; preserve any existing
payload first. No external publishing is part of this procedure. Before/after
rendering produced four byte-identical PNGs and report/payload differences limited
to the two relocated paths. This checks compatibility, not scientific acceptance.
The archival `pytest_m20151.log` mentioned by the audit is not tracked: it was not
recreated or treated as a test result in this migration.


For a path-compatibility replay, run the archived driver from a scratch working
directory. The existing quick mode runs the wall anchors, cylinder comparison
and gradient matrix using the installed solver source.

```sh
repo="$PWD"
work="$(mktemp -d)"
cd "$work"
python "$repo/development/verification/diff_boundary_grad_reports/run_gap_diff_boundary_grad.py" \
  --mode quick --threads 1 --out "$work/result"
```

The [driver migration ledger](../../../docs/architecture/migrations/diff-boundary-driver-handoff-2026-12-02.json)
records the before/after replay, including deviations from the original scientific gates.
