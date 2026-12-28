# P16-N7 LNG wind-load campaign tools

[Published report](../../../docs/P16_N7_LNG_WIND_LOAD.md) · [Renderer](render_report.py)

The [case runner](run_lng_wind_load.py), [campaign builder](build_wind_campaign.py)
and [platform integration probe](inject_wind_table.py) are linked from their
[migration ledger](../../../docs/architecture/migrations/maritime-wind-campaign-tools-2026-12-28.json). The ledger pins the original commands.
The archive requires the original campaign JSON for offline report replay and
an active ship-platform endpoint for the integration probe.
