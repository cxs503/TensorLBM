# IN38-N04 ship-wind report renderer

[The published report](../../../docs/IN38_N04_SHIP_WIND_HYBRID.md) keeps its
original URL. The [renderer](make_ship_wind_report.py) consumes the campaign's
JSON and figures and writes the report and a local publication payload. The
original renderer inputs are absent from the inspected Git tree.

The [case runner](run_ship_wind_campaign.py), [batch driver](run_ship_wind_batch.py)
and [database builder](build_ship_wind_database.py) accept their existing arguments.
The batch driver locates its runner here. Restart prolongation uses the archived
[P16-N7 runner](../p16_n7_lng_wind_load/run_lng_wind_load.py).

The [tool migration ledger](../../../docs/architecture/migrations/maritime-wind-campaign-tools-2026-12-28.json) pins the former commands to their
original revision. The [renderer ledger](../../../docs/architecture/migrations/m5113-in38-n04-report-renderers-2026-12-15.json)
records the renderer's input and output locations.
