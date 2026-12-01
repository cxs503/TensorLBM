# Historical report and capability audit helpers

These are historical report preparation/publication utilities; no new publication or scientific verification is asserted. The originals and exact migration paths are recorded in the [ledger](../../../docs/architecture/migrations/historical-report-audit-tools-handoff-2026-12-01.json).

| Current archive entry | Original record | Verification scope |
| --- | --- | --- |
| [m23186_capability_registry_audit.py](m23186_capability_registry_audit.py) | [README.md](../../../docs/m23186/README.md) | offline static audit parity in disposable checkout |
| [p154w3_n11_publish.py](p154w3_n11_publish.py) | [P154W3_N11_CONVECTIVE_MASS_TRANSFER.md](../../../docs/P154W3_N11_CONVECTIVE_MASS_TRANSFER.md) | original input bundle absent; static path verification |
| [p154w3_n11_post_report.py](p154w3_n11_post_report.py) | [P154W3_N11_CONVECTIVE_MASS_TRANSFER.md](../../../docs/P154W3_N11_CONVECTIVE_MASS_TRANSFER.md) | external publishing not executed |
| [publish_p92w3_n02_report.py](publish_p92w3_n02_report.py) | [P92W3_N02_THERMAL_RADIATION_VERIFICATION.md](../../../docs/P92W3_N02_THERMAL_RADIATION_VERIFICATION.md) | original input absent; external publishing not executed |
| [publish_p93w3_n02_report.py](publish_p93w3_n02_report.py) | [P93W3_N02_radiation_deck_env.md](../../../docs/P93W3_N02_radiation_deck_env.md) | original input absent; external publishing not executed |

The static audit writes reports: run it only in a disposable checkout if needed. Published reports and historical receipts were not overwritten. External report submission is outside this migration; no credentials were accessed and no network operation was performed by these scripts.
