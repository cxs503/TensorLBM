# IN38-N04 ship-wind report renderer

[The published report](../../../docs/IN38_N04_SHIP_WIND_HYBRID.md) keeps its
original URL. The [renderer](make_ship_wind_report.py) consumes the campaign's
JSON and figures and writes the report and a local publication payload. The
original renderer inputs are absent from the inspected Git tree.

The [case runner](../../../scripts/run_ship_wind_campaign.py),
[batch driver](../../../scripts/run_ship_wind_batch.py) and
[database builder](../../../scripts/build_ship_wind_database.py) retain their
published commands. The [migration ledger](../../../docs/architecture/migrations/m5113-in38-n04-report-renderers-2026-12-15.json)
records the renderer's original bytes, output locations and verification scope.
