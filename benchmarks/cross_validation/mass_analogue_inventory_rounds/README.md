# Oscillating-cylinder mass analogue, historical rounds

The [round 1 report](../../../benchmarks/cross_validation/mass_analogue_inventory_rounds/xval_history/XVAL-LBM-NO-MASS-ANALOGUE-IN-OSS-INVENTORY/REPORT.md),
[round 2 report](../../../benchmarks/cross_validation/mass_analogue_inventory_rounds/xval_history/XVAL-LBM-NO-MASS-ANALOGUE-IN-OSS-INVENTORY/r2/REPORT2.md)
and [round 3 report](../../../benchmarks/cross_validation/mass_analogue_inventory_rounds/xval_history/XVAL-LBM-NO-MASS-ANALOGUE-IN-OSS-INVENTORY/r3/REPORT3.md)
retain their published paths. The [archived working bundle](../../../development/verification/mass_analogue_inventory_rounds/)
contains the tracked observations, analysis tools and reference inputs. The
[round 3 audit](../../../docs/m29650/verdict_m23214.md) records the separate
reference dispute and evidence gaps.

From the repository root, copy the archive to a temporary directory before
running the historical analyzers. They write summaries beside their inputs.

```sh
replay=$(mktemp -d)
cp -R development/verification/mass_analogue_inventory_rounds "$replay/"
bundle="$replay/mass_analogue_inventory_rounds"
PYTHONPATH="$PWD/src" python "$bundle/analyze.py"
PYTHONPATH="$PWD/src" python "$bundle/r2/analyze_r2.py"
PYTHONPATH="$PWD/src" python "$bundle/r3/run_r3.py" --list
```

The first two commands reanalyze tracked inputs. The last lists round 3's
declared arms. Full round 3 analysis still lacks original results and fails
while formatting the unavailable threshold crossing. The archived publishing
helpers and external database dependencies were outside this replay.

The [migration ledger](../../../docs/architecture/migrations/mass-analogue-xval-archive-2026-12-05.json)
records the original checksums, old URLs, new paths and replay outcomes.
