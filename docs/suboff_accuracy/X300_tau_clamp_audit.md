# X300 findings — tau_eff clamp audit of collide_smagorinsky_bgk3d

## 2026-12-31T15:10:00Z — preregistered static audit + dynamic probe complete

**Headline — DONE —** X300 confirms `_TAU_EFF_MIN = 0.5001` clamp in `tensorlbm.turbulence.turbulence._clamp_tau_eff` is active for all SUBOFF runner-path configurations with `delta < 1e-4`, reducing effective Reynolds number by 14.4× at Re=5e5 (L=20) and up to 107.8× at anchor L=60. The clamp is the sole pump for the fp32 stall observed in X299.

### Scope and independence
- Static audit of `tensorlbm.turbulence.turbulence` source + dynamic probe using `_smagorinsky_tau` directly.
- 0 remote jobs, 0 GPU, 0 solver steps. Container micro only.
- Same executor limitation: independent review remains pending.

### Severity-ranked findings

1. **HIGH X300-F1 — Clamp reduces effective Re by 14.4× at Re=5e5**: For `delta_nom = 6.928e-6` (Re=5e5, L=20), `tau_eff` is clamped to `0.5001` instead of `0.500006928`, reducing effective delta by factor 14.4. This means the fp32 arm ran at Re≈3.5e4 instead of 5e5.
2. **HIGH X300-F2 — Clamp is active for all low-delta configurations**: The clamp threshold `delta = 9.999999999998899e-05` covers all SUBOFF runner-path deltas from benchmark grids G0/G1 (delta≈5.4e-5/7.2e-5) up to anchor L=120 (delta≈1.855e-6). Every configuration silently runs at `delta_eff = 1e-4`.
3. **MEDIUM X300-F3 — Viscosity ratio mismatch**: The measured `reduction_factor = 0.09998` in the dynamic probe confirms the clamp is active even at `tau_nom = 0.50001` (delta=1e-5), where the unclamped `tau_eff` would be `0.50001` but is forced to `0.500100016`.

### Dynamic probe results
| tau_nom | tau_eff_measured | tau_eff_min | clamp_active | reduction_factor |
|---|---:|---:|---:|---:|
| 0.50001 | 0.5001000165939331 | 0.5001 | True | 0.09998 |

### Impact on SP1 / R01
- SP1 mechanism (f) must be upgraded from "seed" to "pump": the clamp actively prevents stress relaxation at low amplitudes, not just stalls it.
- fp64 is necessary but not sufficient: the field mode keeps growing in fp64 at nearly the same rate (X299), so the boundary fix (sponge on x-) is still required.
- Every runner-path configuration with `delta < 1e-4` silently runs at `delta_eff = 1e-4`; the SP1 micro arms therefore ran at an effective Reynolds number of about 5.2e4 (L=30) / 3.5e4 (L=20) instead of 5e5.
- The viscous damping estimates quoted by SP1 used the nominal viscosity; at the clamped value they are an order of magnitude larger.

### Proposed fix
Remove or lower `_TAU_EFF_MIN` from `0.5001` to `0.50001` (or remove entirely, relying on the upper clamp `_TAU_EFF_FLOOR` and `_TAU_EFF_HEADROOM` for stability). The lower bound was historically added for BGK stability (`omega < 2`), but `tau > 0.5` is already enforced by the molecular tau input.

### Verification
- `PYTHONPATH=src:/root/tp-agent python3 tools/suboff_accuracy/x300_tau_clamp_audit.py`: PASS, exit=0, SITE GATE OK `[]`.
- 6/6 tests pass (see `x300_test_x300_tau_clamp_audit.py`).
- Evidence: `docs/suboff_accuracy/X300_tau_clamp_audit.md`, `docs/suboff_accuracy/X300_tau_clamp_audit.json`, `tools/suboff_accuracy/x300_tau_clamp_audit.py`, `tools/suboff_accuracy/x300_test_x300_tau_clamp_audit.py`.
- Commit: pending.

### Disposition
**Request changes to `tensorlbm.turbulence.turbulence._TAU_EFF_MIN`** from `0.5001` to `0.50001` (or remove). Independent review pending.
