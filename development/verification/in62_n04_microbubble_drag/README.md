# IN62-N04 report renderer

The [published microbubble drag report](../../../docs/IN62_N04_MICROBUBBLE_DR.md)
remains at its original URL. This historical renderer reads `result.json` and
`figures.json` under `artifacts/microbubble_in62_n04/`. Both inputs are absent
from the inspected main tree. The renderer would overwrite the published
Markdown in the checkout and write `/tmp/report_in62_n04.json`.

The monitored paths and the original source revision are recorded in the
[migration ledger](../../../docs/architecture/migrations/in62-n04-report-renderer-2026-12-15.json).
The [current campaign implementation](../../../src/tensorlbm/microbubble/campaign.py)
stays under the maintained package.
