# Draft task decision (not a repo file)

Task: X327 — independent audit of the fast-path C_T normalization (πDL vs analytic S)
across the full fast-path family (suboff_fast_cpu / suboff_fast_dist / suboff_ad / suboff_ad_shard),
with a fail-closed correction tool.

Key numbers (container-verified):
- S_analytic = 5.991554683620843 m² = 0.31576485088492634 L² (SP0 frozen)
- S_πDL = 6.955763269708958 m² = 0.3665802396254134 L²
- ratio πDL/analytic = 1.160927945583803
- C_T_πDL / C_T_analytic = 0.8613799020034133
- rel_err = -13.862009799658672%

This is a real defect: the fast-path C_T is systematically 13.86% lower than the true C_T.
