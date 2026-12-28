# IN23-N03 Flettner rotor-sail verification

The [historical launcher](run_flettner_validation.py) calls the maintained rotor
solver and voyage assessment. The [published report](../../../docs/FLETTNER_ROTOR_SAIL_IN23_N03.md)
gives the original command and records that the force criteria were missed.
Its original case JSON is absent from the tracked tree.

Use `python development/verification/in23_n03_flettner/run_flettner_validation.py --help`
to list the current options. The
[migration ledger](../../../docs/architecture/migrations/cross-solver-and-flettner-launchers-2026-12-29.json)
records the original file and the before-and-after command checks.
