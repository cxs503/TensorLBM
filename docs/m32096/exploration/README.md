Ad-hoc probes kept for audit (not part of the accepted pipeline):

* `exp2.py` — first measurement sweep of the wall-order-parameter model with the
  naive area estimator (shows the +11..+40 deg bias of the round-1 post-processing).
* `exp3.py` — descent convergence (`drift`) and the upper-wall convention
  (`psi_wall_top = -1` vs `= psi_w`): with `psi_wall_top = psi_w` a wetting wall
  drains the drop into the upper film, so the measured angle depends on the box height.
* `exp4.py` — estimator comparison on converged fields (circle fit vs Laplace cap
  inversion, three wall-plane conventions); this is what identified the residual
  +5..+7 deg of the circle fit as a finite-`xi` effect (confirmed by
  `sensitivity.json`).

The accepted numbers come from `benchmarks/LBM-CONTACT-ANGLE-WALL-ORDER/run.py`
and `sensitivity.py` only.
