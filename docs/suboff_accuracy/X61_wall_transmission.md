# X61 - analytic laminar-channel audit of the production wall treatment

Tool: `tools/suboff_accuracy/x61_wall_transmission.py` - schema `suboff-accuracy/x61/wall-transmission/1`

Grid [4, 17, 4], 2500 steps, body force 0.00018, collision viscosity 0.1, dtype float64.

## Arms

| arm | links | u_c/u_analytic | profile RMS rel | tau_actual/(a H/2) | F_bfl | F_law | (F_bfl+F_law-F_actual)/F_actual | k = F_actual/F_law |
|---|---|---|---|---|---|---|---|---|
| control | bfl/stationary | 0.992397 | 7.603e-03 | 1.000000000 | 3.168000e-02 | 2.891524e-02 | -3.285461e-15 | 1.095616 |
| slip_matched | bfl/wall_model_slip | 0.951074 | 4.493e-02 | 1.000000000 | -1.008000e-02 | 4.176000e-02 | -5.694799e-15 | 0.758621 |
| stationary_stress | bfl/stationary | 0.883219 | 1.118e-01 | 1.000000000 | 1.265684e-02 | 1.902316e-02 | +4.161584e-15 | 1.665338 |
| slip_no_stress | bfl/wall_model_slip | 19.834711 | 1.917e+01 | 0.000000000 | 2.600988e-16 | 3.115409e+00 | -9.538940e-01 | 0.000000 |
| slip_exchange3 | bfl/wall_model_slip | 1.651242 | 6.639e-01 | 0.999997391 | -1.007997e-02 | 4.175989e-02 | -1.423704e-14 | 0.758621 |
| slip_split | bfl/wall_model_slip | 12.923210 | 1.204e+01 | 0.627051276 | -6.292366e-03 | 2.615735e-02 | -1.961335e-13 | 0.759442 |
| cell_swap_only | cell_swap/stationary | 1.140851 | 1.409e-01 | 0.999999992 | 0.000000e+00 | 0.000000e+00 | -1.000000e+00 | n/a |
| null | none/stationary | 13.077530 | 1.229e+01 | 0.000000000 | 0.000000e+00 | 0.000000e+00 | -1.000000e+00 | n/a |

## Steady arms

- `control`: tau_actual/(a H/2) = 1.000000000 -> steady
- `slip_matched`: tau_actual/(a H/2) = 1.000000000 -> steady
- `stationary_stress`: tau_actual/(a H/2) = 1.000000000 -> steady
- `slip_no_stress`: tau_actual/(a H/2) = 0.000000000 -> NOT steady
- `slip_exchange3`: tau_actual/(a H/2) = 0.999997391 -> NOT steady
- `slip_split`: tau_actual/(a H/2) = 0.627051276 -> NOT steady
- `cell_swap_only`: tau_actual/(a H/2) = 0.999999992 -> steady
- `null`: tau_actual/(a H/2) = 0.000000000 -> NOT steady

## Findings

### F1 - HARNESS_VALID

the production no-slip BFL link treatment reproduces the analytic Poiseuille profile and the exact channel momentum identity.

```json
{
  "profile_rms_rel": 0.007603305798835568,
  "tau_actual_ratio": 0.9999999995244884,
  "u_center_ratio": 0.9923966941934025
}
```

### F2 - TOTAL_FORCE_EXACT

the reported wall force (link exchange plus applied wall-law traction) equals the momentum actually removed from the fluid.

```json
{
  "max_abs_accounting_gap_rel": 5.6947992908053145e-15
}
```

### F3 - FRICTION_ONLY_BIASED

the wall-law traction alone does not equal the total wall stress: the slip-mode links carry the remainder, so a friction-only coefficient is biased.

```json
{
  "k_actual_over_law": 0.7586206896606519,
  "law_over_actual": 1.318181818172297,
  "link_share_of_law": -0.24137931033934812,
  "u_center_ratio": 0.9510735925407415
}
```

### F4 - WALL_MODEL_INACTIVE

with the production viscosity split the wall law falls into its viscous branch in this low-Reynolds channel and transmits almost no stress, so the run does not reach a steady state.

```json
{
  "steady": false,
  "tau_actual_ratio": 0.6270512758531236,
  "u_center_ratio": 12.92321033707165
}
```

### F5 - LINKS_DROPPED

the production link builder is non-periodic and silently drops the links that cross a periodic wrap.

```json
{
  "grid": [
    4,
    17,
    4
  ],
  "missing_fraction": 0.2,
  "missing_links": 32,
  "periodic_links": 160,
  "production_links": 128
}
```

### F6 - LEGACY_PATH_UNREPORTED

the legacy collide-everywhere plus solid-cell-swap wall treatment has a first-order wall-position error and reports no force at all.

```json
{
  "accounting_gap_rel": -1.0,
  "force_bfl": 0.0,
  "force_law": 0.0,
  "u_center_ratio": 1.1408509329064134
}
```

### F7 - CLAIMS_BELOW_FRICTION_LINE

the wall-model module documents validation values at Re = 2e6 that are not physically possible for a total resistance coefficient.

```json
{
  "ittc_1957_C_F": 0.004054304100826604,
  "rows": {
    "ct_total_0.0040": {
      "claimed_C_T": 0.004,
      "claimed_minus_C_F": -5.430410082660382e-05,
      "claimed_over_C_F": 0.9866058145920696,
      "ittc_1957_C_F_at_Re_2e6": 0.004054304100826604,
      "physically_possible_total_resistance": false
    },
    "ct_total_range_high": {
      "claimed_C_T": 0.0039,
      "claimed_minus_C_F": -0.00015430410082660408,
      "claimed_over_C_F": 0.9619406692272678,
      "ittc_1957_C_F_at_Re_2e6": 0.004054304100826604,
      "physically_possible_total_resistance": false
    },
    "ct_total_range_low": {
      "claimed_C_T": 0.0035,
      "claimed_minus_C_F": -0.0005543041008266038,
      "claimed_over_C_F": 0.863280087768061,
      "ittc_1957_C_F_at_Re_2e6": 0.004054304100826604,
      "physically_possible_total_resistance": false
    }
  }
}
```

## Control-volume observer diagnostic (not gated)

the control-volume faces of this channel geometry cut through solid cells, so the observer's number is a diagnostic and is not gated; the gated quantity is the exact momentum balance of the driven channel.

- `control`: (F_cv + body impulse) / analytic wall force = 1.042786
- `slip_matched`: (F_cv + body impulse) / analytic wall force = 1.064178
- `stationary_stress`: (F_cv + body impulse) / analytic wall force = 1.017094
- `slip_no_stress`: (F_cv + body impulse) / analytic wall force = 7.001051
- `slip_exchange3`: (F_cv + body impulse) / analytic wall force = 1.338784
- `slip_split`: (F_cv + body impulse) / analytic wall force = 5.220631
- `cell_swap_only`: (F_cv + body impulse) / analytic wall force = 1.101010
- `null`: (F_cv + body impulse) / analytic wall force = 0.000000

## Reproduce

```
PYTHONPATH=src python3 tools/suboff_accuracy/x61_wall_transmission.py --selftest
PYTHONPATH=src python3 tools/suboff_accuracy/x61_wall_transmission.py --run
PYTHONPATH=src python3 tools/suboff_accuracy/x61_wall_transmission.py --check
PYTHONPATH=src python3 -m pytest tools/suboff_accuracy/x61_test_wall_transmission.py -q
```

`--run` executes every arm in one process; `--run --arms <name>` writes a single arm to `--arm-dir` and `--assemble` rebuilds this evidence from the per-arm files.

## Gates and verdict

- `control_profile`: value 0.992397, tolerance 0.02, pass = True
- `control_momentum_identity`: value 1, tolerance 1e-06, pass = True
- `null_momentum_conservation`: value 1.90119e-13, tolerance 1e-06, pass = True

- harness valid: True
- verdict: **OUTSIDE_PREREGISTERED_BANDS**

## Documented validation claims of the wall-model module

ITTC-1957 C_F at Re = 2e6: 0.004054

| claim | claimed C_T | claimed - C_F | claimed / C_F | physically possible |
|---|---|---|---|---|
| ct_total_0.0040 | 0.004000 | -5.430410e-05 | 0.986606 | False |
| ct_total_range_low | 0.003500 | -5.543041e-04 | 0.863280 | False |
| ct_total_range_high | 0.003900 | -1.543041e-04 | 0.961941 | False |

Verdict: **CLAIMS_BELOW_FRICTION_LINE** - a total resistance coefficient below the model-ship friction line is not physically possible; the 0.0040 value coincides with the ITTC-1957 friction line at Re = 2e6 to four digits.
