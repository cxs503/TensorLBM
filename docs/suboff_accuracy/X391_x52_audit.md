# X391 findings — Audit of X52 ct_reference fix (per-anchor values required)

Lane: X391 (kind=audit, target=X52/m37489). prereg: prereg/X391.json.

## 2027-01-02T14:30:00Z — Audit scope

- Target: X52 fix from m37489 (commit 3d62c110f, merged as #4682)
- X52 identified: 4/4 bare-hull artifacts have ct_reference=0.003667 (AFF-8) instead of AFF-1
- X52 fix: replaced all 4 artifacts with ct_reference=0.003142 (single value)
- **Audit finding: X52 fix is INCOMPLETE — uses single value for all anchors, but each anchor has different speed and thus different C_T from Table 14**

## 2027-01-02T14:35:00Z — Independent verification

### Reference data (Table 14, bare hull, WSA=5.998 m²)

Computed from `SUBOFF_TOW_TANK_RESISTANCE_TABLE14` in `src/tensorlbm/suboff_reference_data.py`:

| Anchor | Speed (kn) | Re_L | R (N) | C_T (correct) | X52 fix value | rel_diff |
|--------|-----------|------|-------|---------------|---------------|----------|
| A1     | 5.92      | 1.1647e7 | 87.4  | 0.003142      | 0.003142      | 0.00%   |
| A3     | 11.84     | 2.3295e7 | 332.9 | 0.002992      | 0.003142      | 4.77%   |
| A5     | 16.00     | 3.1479e7 | 576.9 | 0.002839      | 0.003142      | 9.63%   |
| G0     | 5.92      | 1.1647e7 | 87.4  | 0.003142      | 0.003142      | 0.00%   |

### Verification command

```python
from src.tensorlbm.suboff_reference_data import SUBOFF_TOW_TANK_RESISTANCE_TABLE14
L, rho, kn_to_ms, WSA = 4.356, 1000, 0.514444, 5.998
for anchor, speed in [('A1',5.92),('A3',11.84),('A5',16.0),('G0',5.92)]:
    for p in SUBOFF_TOW_TANK_RESISTANCE_TABLE14:
        if p.hull_type=='bare_hull' and abs(p.speed_knots-speed)<0.01:
            CT = p.resistance_n / (0.5*rho*(p.speed_knots*kn_to_ms)**2 * WSA)
            print(f'{anchor}: C_T={CT:.6f}')
            break
```

### Result

- A1: PASS (0.00% diff)
- A3: FAIL (4.77% diff) — X52 fix value 0.003142 vs correct 0.002992
- A5: FAIL (9.63% diff) — X52 fix value 0.003142 vs correct 0.002839
- G0: PASS (0.00% diff)

## 2027-01-02T14:40:00Z — Root cause

The X52 fix script (`tools/suboff_accuracy/x52_fix_ct_reference.py`) uses a single constant `AFF1_VAL = 0.003142` for all bare-hull artifacts. This is only correct for the 5.92 kn anchor (A1, G0). A3 (11.84 kn) and A5 (16.0 kn) have different experimental C_T values from Table 14.

The fix script does not look up per-anchor C_T from Table 14; it blindly replaces 0.003667 with 0.003142 for all bare-hull paths.

## 2027-01-02T14:45:00Z — Disposition

**request changes** — X52 fix is incomplete. The fix must use per-anchor C_T values from Table 14:
- A1 (5.92 kn): 0.003142
- A3 (11.84 kn): 0.002992
- A5 (16.0 kn): 0.002839
- G0 (5.92 kn): 0.003142

A corrected fix tool is provided in `tools/suboff_accuracy/x391_per_anchor_ct_reference.py`.

## 2027-01-02T14:50:00Z — Evidence

- X52 fix summary: `docs/suboff_accuracy/x52_fixed/x52_fix_summary.json` (all 4 set to 0.003142)
- Original artifacts: `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-{A1,A3,A5,A1-G0}.json` (all still 0.003667)
- Reference data: `src/tensorlbm/suboff_reference_data.py::SUBOFF_TOW_TANK_RESISTANCE_TABLE14`
- Benchmark conventions: `benchmarks/LBM-SUBOFF-BENCH/case.json` (WSA=5.998)
