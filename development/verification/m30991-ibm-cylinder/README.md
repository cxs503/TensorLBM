# m30991 IBM cylinder verification campaign

The [published mission report](../../../docs/m30991/report.md) records the Re=100 and Re=1000 protocol. The [campaign runner](run_campaign.py) resolves its helper package alongside itself and takes the canonical `src/` path through `--lbm-src`. Keep result and checkpoint directories outside the tracked source tree. The [pytest suite](tests/test_ibm_cylinder_validation.py) remains with the original campaign.

The original results, summary and figure inputs are absent from the tracked delivery. The historical formatting and publication scripts were preserved. The publisher was not invoked during this migration.
