# HONEST-FAIL — full SUBOFF geometry AD/FD audit: 7/7 axes active, max error 1.656e-05

## 1. Case introduction
The case is the full SUBOFF solid (bare hull plus sail and cruciform fins) on the production-style grid at `L=20`.  The solver uses FP64, `Re=1000`, `u_in=0.06`, soft-band `epsilon=0.5`, and `30` steps from the rest initialization.  The objective is the window-mean momentum-exchange drag coefficient on the full solid.

## 2. Method
A task-local adapter evaluates the differentiable union SDF from `diff_voxelize` and feeds it through the existing GEMM and eager rollout interfaces.  One AD baseline, one bitwise repeat, one eager baseline, one bare-hull negative control, and centered finite differences at relative steps 0.0001, 3e-05 are run from the same configuration.  Acceptance thresholds were fixed before execution.

## 3. Numerical results
| parameter | g_AD | g_FD | relative error |
|---|---|---|---|
| r_over_l | -136.183395639 | -136.183396989 | 9.909e-09 |
| sail_scale | 1.30297668697 | 1.30297670038 | 1.029e-08 |
| fin_scale | -8.82492256025 | -8.82497629927 | 6.089e-06 |
| l_over_d_mult | -2.13434556943 | -2.1343453749 | 9.114e-08 |
| nose_len_mult | 0.00871166197544 | 0.00871180625417 | 1.656e-05 |
| stern_len_mult | -0.356636116558 | -0.356636574192 | 1.283e-06 |
| sail_x_mult | -3.49219340717 | -3.49219154796 | 5.324e-07 |

- Full/bare solid volume: `136.2380038` / `118.963321007` lattice units cubed.
- Maximum AD/FD relative error over both steps: `1.65612870931e-05`.
- GEMM/eager force-history maximum relative error: `9.59483756206e-16`.
- GEMM/eager gradient maximum relative error: `4.69938734405e-14`.
- Bare-hull appendage gradients: `{'sail_scale': 0.0, 'fin_scale': 0.0, 'sail_x_mult': 0.0}`.
- Full-geometry appendage absolute gradients: `{'sail_scale': 1.302976686970645, 'fin_scale': 8.824922560247428, 'sail_x_mult': 3.4921934071706873}`.

## 4. Result figure
![AD and finite-difference gradients with per-parameter errors](gradient_audit.png)

The left panel compares AD with the first centered-FD step; the right panel shows the relative error at both predeclared steps on a logarithmic scale.

## 5. Notes and limitations
This is a small-scale numerical-consistency audit, not an experimental SUBOFF drag prediction.  The smooth union SDF and sigmoid occupancy are differentiable surrogates of the CAD solid; their grid convergence and engineering accuracy are not established here.  The bare-hull normalization is retained so the new full-solid path is directly comparable with the existing AD chain.

## 6. Error judgment
- AD versus centered FD: maximum relative error `1.65612870931e-05`; **<3%**.
- GEMM versus eager force history: `9.59483756206e-16`; **<3%**.
- GEMM versus eager gradients: `4.69938734405e-14`; **<3%**.
- Experimental/reference C_T error: **not assessed**, because this run is an AD/FD consistency audit and uses no experimental reference.

Disposition: **pending independent review**; the executor does not self-approve engineering usability.
