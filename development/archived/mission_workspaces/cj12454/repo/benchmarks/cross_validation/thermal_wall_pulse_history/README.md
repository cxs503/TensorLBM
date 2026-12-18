# Thermal Wall Pulse History

Historical D3Q7 wall-pulse and interval-budget test-suite records. Preserve every distinct measured result and recorded regression command; no fresh numerical replay, no scientific acceptance.

## Additional recorded rounds

| Historical file | Recorded revision | Recorded test count |
| --- | --- | ---: |
| [d3q7_pulse_window_heat_errors.json](evidence/d3q7_pulse_window_heat_errors.json) | `682fad116b65f5ebd43ab5fe8b17f56d1a4d9af9` | 9 |
| [d3q7_wall_pulse_above_threshold.json](evidence/d3q7_wall_pulse_above_threshold.json) | `0a900d407415f88e23b10f7f72640e40a72e4db9` | 8 |
| [d3q7_wall_pulse_cooldown.json](evidence/d3q7_wall_pulse_cooldown.json) | `896c77815b2b63e2dea69f8d419faf584a7aa356` | 8 |
| [d3q7_wall_pulse_endpoint_flux.json](evidence/d3q7_wall_pulse_endpoint_flux.json) | `a1fe7d808900d9ff8cd690ff4f612a09aecc6325` | 8 |
| [d3q7_wall_pulse_excess_heat.json](evidence/d3q7_wall_pulse_excess_heat.json) | `19b93daef2e8d98323bc6e386b70479d4a689b3e` | 8 |
| [d3q7_wall_pulse_fixed_links.json](evidence/d3q7_wall_pulse_fixed_links.json) | `58b17a64a45f60aed987c1acd70593153f61f429` | 8 |
| [d3q7_wall_pulse_interior_peak.json](evidence/d3q7_wall_pulse_interior_peak.json) | `72e74b6dd5d76d1fc5b2b333f6e3852d73e3f1b0` | 9 |
| [d3q7_wall_pulse_link_heat.json](evidence/d3q7_wall_pulse_link_heat.json) | `500b4cc2818dd83412d7c1981aa4e2cfd9bae18d` | 8 |
| [d3q7_wall_pulse_peak_heat.json](evidence/d3q7_wall_pulse_peak_heat.json) | `044cb7c16ba592f4faeb953db917630baea4d0f1` | 9 |
| [d3q7_wall_pulse_peak_width.json](evidence/d3q7_wall_pulse_peak_width.json) | `04ec3480bdafa21022c99dd8003b48f775cb85b3` | 9 |
| [d3q7_wall_pulse_rise_times.json](evidence/d3q7_wall_pulse_rise_times.json) | `c6fbe7d84265a66aa87254e5a630ca76aea626d1` | 8 |
| [d3q7_wall_pulse_threshold_times.json](evidence/d3q7_wall_pulse_threshold_times.json) | `95944f91088b48ac5b9f8c158d7e8e6a86229c6b` | 8 |

Current source/test navigation (not a current replay):

- [src/tensorlbm/thermal3d.py](../../../src/tensorlbm/thermal3d.py)
- [src/tensorlbm/thermal_common.py](../../../src/tensorlbm/thermal_common.py)
- [tests/test_thermal3d_budget.py](../../../tests/test_thermal3d_budget.py)

[Extension migration ledger](../../../docs/architecture/migrations/thermal-root-evidence-extension-2026-11-29.json).
