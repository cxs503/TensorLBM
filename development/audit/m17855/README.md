# m17855 board audit

The [published report](../../../docs/board_audit_m17855.md) and
[probe command](../../../scripts/audit_m17855_probe.py) retain their documented
paths. The original [JSON verdict](verdict_m17855.json) and
[SQL verdict](verdict_m17855.sql) record the historical scope.

The [DB helper](dbq_m17855.py) and [publisher](publish_audit_report_m17855.py)
belong to this mission. The original private workspace paths are embedded in
the source. The database helper needs TensorPlatform configuration. The
publisher needs TensorPlatform credentials and the original probe JSON and
figure. Their byte-identical scripts were compiled during migration. No
database or publication actions were executed.

The [migration ledger](../../../docs/architecture/migrations/m17855-private-audit-helpers-2026-12-10.json) records original paths,
checksums and retained dependencies.
