# X08 - SUBOFF bare-hull voxel topology audit

## Scope and independence

- Reconstructs the solid-fluid boundary directly from the production boolean mask.
- Uses six-connected labelling for solids and enclosed fluid cavities.
- Checks edge incidence and vertex links instead of inferring topology from cell count or area.
- No solver step, force history, C_T, stationarity assessment, or remote job is used.

## Frozen definitions

- `solid_connectivity`: 6-connected face neighbours.
- `fluid_connectivity`: 6-connected face neighbours; corner/edge-only contact is not a passage.
- `closed_boundary`: every boundary edge is incident to exactly two quads.
- `manifold_vertex`: vertex link is one connected cycle with all link degrees equal to two.
- `euler_rule`: connected closed orientable boundary has chi=2-2g, hence chi<=2 and even.

## X01 reproduction

| L (lu) | archived cells | measured cells | archived faces | measured faces | topology |
|---:|---:|---:|---:|---:|---|
| 30 | 227 | 227 | 350 | 350 | True |
| 40 | 629 | 629 | 718 | 718 | True |
| 60 | 1785 | 1785 | 1510 | 1510 | True |
| 90 | 6307 | 6307 | 3510 | 3510 | True |
| 120 | 14269 | 14269 | 6230 | 6230 | True |
| 180 | 49677 | 49677 | 13598 | 13598 | True |
| 240 | 116629 | 116629 | 24550 | 24550 | True |

## Production length ladder

| L (lu) | cells | components | cavities | faces | nonmanifold edges | bad vertices | chi | pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 77 | 1 | 0 | 206 | 0 | 0 | 2 | True |
| 30 | 227 | 1 | 0 | 350 | 0 | 0 | 2 | True |
| 40 | 629 | 1 | 0 | 718 | 0 | 0 | 2 | True |
| 60 | 1785 | 1 | 0 | 1510 | 0 | 0 | 2 | True |
| 90 | 6307 | 1 | 0 | 3510 | 0 | 0 | 2 | True |
| 120 | 14269 | 1 | 0 | 6230 | 0 | 0 | 2 | True |
| 180 | 49677 | 1 | 0 | 13598 | 0 | 0 | 2 | True |
| 240 | 116629 | 1 | 0 | 24550 | 0 | 0 | 2 | True |

## L=40 full phase grid

- Grid: 8 x 8 x 8 = 512 rows; expected 512.
- Passed: 512; failed: 0.
- Solid cells range: 511 to 644.
- Boundary faces range: 584 to 722.
- Maximum components/cavities/nonmanifold edges/bad vertices: 1/0/0/0.
- Euler characteristics: [2].

## Predeclared counterexamples

| case | accepted | components | cavities | nonmanifold edges | bad vertices | reasons |
|---|---:|---:|---:|---:|---:|---|
| empty_mask | false | - | - | - | - | TopologyContractError |
| two_separated_cubes | false | 2 | 0 | 0 | 0 | not_single_six_connected_component, inconsistent_euler_characteristic |
| edge_touching_cubes | false | 2 | 0 | 1 | 2 | not_single_six_connected_component, boundary_edge_incidence_not_two, boundary_vertex_link_not_single_cycle, inconsistent_euler_characteristic |
| vertex_touching_cubes | false | 2 | 0 | 0 | 1 | not_single_six_connected_component, boundary_vertex_link_not_single_cycle, inconsistent_euler_characteristic |
| hollow_3x3x3_shell | false | 1 | 1 | 0 | 0 | enclosed_six_connected_fluid_cavity, inconsistent_euler_characteristic |
| hollow_5x5x5_shell | false | 1 | 1 | 0 | 0 | enclosed_six_connected_fluid_cavity, inconsistent_euler_characteristic |
| two_enclosed_cavities | false | 1 | 2 | 0 | 0 | enclosed_six_connected_fluid_cavity, inconsistent_euler_characteristic |
| shell_plus_inner_cube | false | 2 | 1 | 0 | 0 | not_single_six_connected_component, enclosed_six_connected_fluid_cavity, inconsistent_euler_characteristic |
| two_disconnected_shells | false | 2 | 2 | 0 | 0 | not_single_six_connected_component, enclosed_six_connected_fluid_cavity, inconsistent_euler_characteristic |
| checkerboard_3x3x3 | false | 14 | 1 | 36 | 32 | not_single_six_connected_component, enclosed_six_connected_fluid_cavity, boundary_edge_incidence_not_two, boundary_vertex_link_not_single_cycle, inconsistent_euler_characteristic |
| connected_edge_nonmanifold | false | 1 | 0 | 1 | 2 | boundary_edge_incidence_not_two, boundary_vertex_link_not_single_cycle |
| connected_edge_nonmanifold_transposed | false | 1 | 0 | 1 | 2 | boundary_edge_incidence_not_two, boundary_vertex_link_not_single_cycle |
| solid_block_plus_separated_cube | false | 2 | 0 | 0 | 0 | not_single_six_connected_component, inconsistent_euler_characteristic |
| cavity_with_diagonal_fluid_contact | false | 1 | 1 | 0 | 1 | enclosed_six_connected_fluid_cavity, boundary_vertex_link_not_single_cycle, inconsistent_euler_characteristic |

## Positive controls

| case | accepted | components | cavities | nonmanifold edges | bad vertices | chi |
|---|---:|---:|---:|---:|---:|---:|
| single_cube | true | 1 | 0 | 0 | 0 | 2 |
| two_by_two_by_two_block | true | 1 | 0 | 0 | 0 | 2 |
| full_domain | true | 1 | 0 | 0 | 0 | 2 |
| through_hole_torus | true | 1 | 0 | 0 | 0 | 0 |

## Verdicts

- `x01_cells_exact`: true.
- `x01_boundary_faces_exact`: true.
- `x01_topology_passed`: true.
- `all_lengths_passed`: true.
- `all_512_phases_passed`: true.
- `all_counterexamples_rejected`: true.
- `all_positive_controls_accepted`: true.
- `all_input_contract_cases_rejected`: true.
- `all_passed`: true.

## Interpretation limits

- A closed manifold voxel boundary is necessary but not sufficient for hydrodynamic accuracy.
- The audit does not validate the analytic profile transcription, wetted-area normalization, or force calculation.
- Six-connected fluid is a discrete modelling choice; corner/edge-only contact is not treated as a finite passage.
- Geometry ratios and topology invariants are not C_T error estimates.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x08_voxel_topology.py --out docs/suboff_accuracy/X08_voxel_topology.json --md docs/suboff_accuracy/X08_voxel_topology.md
PYTHONPATH=src:. python3 tools/suboff_accuracy/x08_voxel_topology.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x08_test_voxel_topology.py
```
