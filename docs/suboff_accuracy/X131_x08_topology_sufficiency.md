# X131 — adversarial sufficiency audit of the X08 bare-hull topology gate

## Scope

X08 is reproduced from its committed evidence, then challenged with two bare-hull failure classes: domain-boundary contact and nonzero genus. The X131 reference gate keeps X08's generic manifold checks and adds zero domain-boundary contact plus Euler characteristic exactly two.

## Reproduction

- X01 rows: **7/7**
- Resolution rows: **8/8**
- Phase rows: **512/512**
- All archived facts reproduced: **True**

## Counterexamples

| case | class | X08 passed | boundary cells | Euler X08 | Euler X131 | X131 passed |
|---|---|---:|---:|---:|---:|---:|
| corner_cube | domain_boundary_contact | True | 1 | 2 | 2 | False |
| face_center_cube | domain_boundary_contact | True | 1 | 2 | 2 | False |
| edge_center_cube | domain_boundary_contact | True | 1 | 2 | 2 | False |
| full_domain | domain_boundary_contact | True | 26 | 2 | 2 | False |
| boundary_slab | domain_boundary_contact | True | 9 | 2 | 2 | False |
| boundary_block | domain_boundary_contact | True | 9 | 2 | 2 | False |
| through_hole_z | nonzero_genus | True | 0 | 0 | 0 | False |
| through_hole_x | nonzero_genus | True | 0 | 0 | 0 | False |
| through_hole_y | nonzero_genus | True | 0 | 0 | 0 | False |
| rectangular_through_hole | nonzero_genus | True | 0 | 0 | 0 | False |
| two_through_holes | nonzero_genus | True | 0 | -2 | -2 | False |
| three_through_holes | nonzero_genus | True | 0 | -4 | -4 | False |

## Legal controls

Strict reference gate passed **7/7** legal controls.

| case | boundary cells | Euler X08 | Euler X131 | X131 passed |
|---|---:|---:|---:|---:|
| center_cube | 0 | 2 | 2 | True |
| centered_block | 0 | 2 | 2 | True |
| centered_rectangular_block | 0 | 2 | 2 | True |
| production_L20 | 0 | 2 | 2 | True |
| production_L30 | 0 | 2 | 2 | True |
| production_L40 | 0 | 2 | 2 | True |
| production_L60 | 0 | 2 | 2 | True |

## Findings and disposition

- X08 false accepts: **12/12**
- Domain-boundary false accepts: **6/6**
- Nonzero-genus false accepts: **6/6**
- X131 strict rejections: **12/12**
- Target gate pass: **False**
- X131 strict reference pass: **True**

- **X131-F1 (major, blocking=True)** — X08 accepts solids touching the computational-domain boundary. Evidence: corner_cube, face_center_cube, edge_center_cube, full_domain, boundary_slab, boundary_block. Remediation: Require zero solid cells on all six domain-boundary planes for a bare-hull gate.
- **X131-F2 (major, blocking=True)** — X08 accepts nonzero-genus closed manifolds. Evidence: through_hole_z, through_hole_x, through_hole_y, rectangular_through_hole, two_through_holes, three_through_holes. Remediation: Require Euler characteristic exactly two for the appendage-free SUBOFF bare hull.

## Interpretation limits

- The audit establishes gate sufficiency, not hydrodynamic accuracy or stationarity.
- The strict genus-zero rule is specific to the appendage-free AFF-1 bare hull.
- No solver step, force history, C_T, or remote computation is used.

Status: pending independent review.
