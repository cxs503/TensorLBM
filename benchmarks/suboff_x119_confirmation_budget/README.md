# SUBOFF confirmation budget (X119 and X296)

Use the [X296 report](../../docs/suboff_accuracy/X296_x119_regen.md) and
[regenerated JSON](../../docs/suboff_accuracy/X296_x119_regen.json) for the
current-source static check. From the repository root:

```sh
PYTHONPATH=src python tools/suboff_accuracy/x119_confirm_budget.py --check \
  --output docs/suboff_accuracy/X296_x119_regen.json \
  --markdown docs/suboff_accuracy/X296_x119_regen.md
```

The [original X119 JSON](../../docs/suboff_accuracy/X119_confirm_budget.json)
remains the historical input to X125, X134 and X289. The default check
reproduces its source-fingerprint mismatch. The
[verification record](static-replay.json) pins both revisions of the JSON
and the raw throughput inputs. No row qualifies for selection and this check
does not run the solver or certify resistance.
