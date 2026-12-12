# m31521 — MCMP layered Poiseuille R1 solver-fix: STATUS (honest, incomplete)

Anchor: BENCH-LBM-MCMP-POISEUILLE-REFINED
Case: benchmarks/LBM-MCMP-POISEUILLE-REFINED (code LBM-MCMP-POISEUILLE-REFINED)

## What was actually done this round
1. Confirmed working tree clean on agent/m31521 (up to date with origin/main @ 7639fdb49).
2. Attempted the mandated first step `git merge --no-edit agent/m31512`.
   - Result: `fatal: refusing to merge unrelated histories`.
   - `git merge-base agent/m31521 agent/m31512` -> empty (no common ancestor).
   - The m31512 branch head is e7abd4cd8 ("move the machine artifacts into the
     tracked evidence/ tree"). Its 5 commits (901c12937..e7abd4cd8) are the R1
     verdict + reference audit + field-replay probe + friction record.
   - NOT yet cherry-picked. This is a real blocker for the "merge first" step.
3. Reviewed the previous round's (m31512) verdict summary carried in the task brief.

## Previous round (m31512) result — carried forward, NOT re-derived here
- interface_position: PASS  got 0.4848 vs ref 0.5 (rel err 3.04% < 5%)
- flow_rate:          PASS  got 0.0152 (abs bound 0.025)
- spurious_current:   FAIL  got 0.2049 vs threshold 0.005  (41x over)
- m31512 conclusion: "the Shan-Chen two-component model, not the harness, is the blocker."
- Notable side signals: mass_drift_1 ~0.014, mass_drift_2 ~0.020 (1.4%/2.0% mass
  drift), u_max_mix 0.0471 vs analytic 0.0501 (-5.8%).

## Why this round is INCOMPLETE (honest)
- The turn budget was exhausted during the merge/investigation phase. I did NOT
  reproduce the failure, did NOT read the solver source, and did NOT implement or
  test any fix. There is no new verdict.json and no regression test from this round.
- I will not fabricate a PASS or a "fix" I did not run.

## Assessment of the failure mode (physics, to be confirmed by next agent)
- A spurious-current ratio of 0.2049 (transverse |u_y| ~20% of |u_x|) is far above
  the typical Shan-Chen spurious-current magnitude and is suspicious enough to
  warrant checking for an implementation bug before concluding "model limitation":
  candidates to inspect (in priority order):
    1. `wall_mode = "mirror"` — non-standard BC; a mirror/reflective treatment of
       the two components at the channel walls can inject a spurious transverse
       velocity. Compare against bounce-back / Zou-He.
    2. Mass drift (1.4%/2.0%) — poor mass conservation is consistent with a
       forcing/velocity-reconstruction inconsistency (Guo forcing + Shan-Chen
       force coupling).
    3. Interface drift (flow_rate 0.0152, non-zero) — a slowly advecting diffuse
       interface tilts, giving the free-energy force a transverse component.
    4. tau split (tau_lower 1.0 / tau_upper 0.75, M=0.5) — verify the per-component
       collision uses the correct tau and that the mixed velocity is mass-weighted.
- If, after those checks, the transverse current persists at O(0.1), the honest
  classification is a physics/resolution limitation of the diffuse-interface
  Shan-Chen model at this grid (ny=33, interface_width=3.0), and the correct
  outcome is honest-FAIL with the required conditions stated (finer grid /
  interface-width reduction / anti-spurious-current force model).

## Required conditions to reach the gate (if it is a model limit)
- Finer resolution (larger ny) and/or narrower interface (interface_width < 3.0)
  to shrink the diffuse-interface spurious current below the 0.005 band, OR
- An anti-spurious-current / correct-force Shan-Chen variant, OR
- A confirmed BC fix (mirror -> standard) if that is the actual bug.

## Next-agent checklist (minimal, verifiable)
1. Resolve the merge: `git cherry-pick 901c12937..e7abd4cd8` (or merge with
   --allow-unrelated-histories after confirming the m31512 tree is the intended base).
2. Reproduce: run the suggested_command, confirm spurious_current ~0.2049.
3. Bisect the four candidates above with a unit test each (pre-fix fail / post-fix pass).
4. Add a regression test under tests/ that fails before the fix and passes after.
5. Re-run, rewrite verdict.json (mission_id=31521), headline starts with PASS/FAIL.
