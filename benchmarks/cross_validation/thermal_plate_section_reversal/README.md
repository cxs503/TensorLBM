# Thermal Plate Section Reversal

Two historical D3Q7 plate section-reversal records, including the separately recorded double-reversal round. The existing actual runner is moved with the records; original results and commands stay byte-identical. No new scientific acceptance.

## Additional recorded rounds

| Historical file | Recorded revision | Recorded test count |
| --- | --- | ---: |
| [d3q7_plate_double_section_reversal.json](evidence/d3q7_plate_double_section_reversal.json) | `87325c30fe8d881f9b0448fae1c32aae7d711044` | 306 |
| [d3q7_plate_section_reversal.json](evidence/d3q7_plate_section_reversal.json) | `3705d80daa4f047988d5868ce960b70477d2a02c` | 306 |

Current source/test navigation (not a current replay):

- [plate_section_reversal.py](plate_section_reversal.py)
- [src/tensorlbm/thermal_common.py](../../../src/tensorlbm/thermal_common.py)
- [tests/test_thermal_common.py](../../../tests/test_thermal_common.py)

[Extension migration ledger](../../../docs/architecture/migrations/thermal-root-evidence-extension-2026-11-29.json).

The maintained case entry is now:

```sh
PYTHONPATH=src python benchmarks/cross_validation/thermal_plate_section_reversal/plate_section_reversal.py --help
```

The archived result JSONs deliberately retain their original command, including the old root script path. Use the mapped new path for the same CLI; the original command remains runnable on its recorded historical revision. Only CLI help was checked here; no solver execution or new verdict.
