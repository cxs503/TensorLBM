# D2Q9/SRT reference availability audit (m17996)

The [published report](../../../docs/xval_negative_no_oss_reference_report.md)
links the [original protocol](../../../docs/board_audit/m18157/evidence/predeclared.json)
and [recorded summary](../../../docs/board_audit/m18157/evidence/summary.json).
The [archived driver](../../../development/verification/m17996_negative_oss_reference/xval_negative_no_oss_reference.py)
can still be invoked from the repository root.

```sh
python development/verification/m17996_negative_oss_reference/xval_negative_no_oss_reference.py --help
```

The historical campaign compared eight D2Q9/SRT Taylor–Green runs against
lbmpy 2.0 and a closed-form reference. Its stored summary records 16 passing
comparisons against the original 15% limit. Its largest recorded lbmpy
difference is 0.155975%. Six other capabilities were withheld in the recorded
environment because the probe found no usable reference for them.

Six of the eight individual cell result files are available in the tracked
audit bundle. The stored summary also contains results for the two cells
whose separate result files are missing. The original and independent audit
records retain their scope. The migration checked CLI compatibility and
recomputed the threshold classifications from the stored numbers.

The [migration ledger](../../../docs/architecture/migrations/m17996-negative-oss-reference-2026-12-10.json)
records the original file checksums, evidence coverage and replay requirements.
