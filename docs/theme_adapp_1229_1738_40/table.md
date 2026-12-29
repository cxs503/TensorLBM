| direction | param | steps | ad64 | ad32 | fp64 best rel (h) | ad32 vs ad64 | sigma_f | fd32 best rel (h) | fd32 legacy rel | floor max ratio | G1 | G2 | G3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| periodic_tau | tau | 6 | -2.815562895e-04 | -2.815529006e-04 | 3.784e-09 (1e-05) | 1.204e-05 | 7.156e-09 | 1.980e-04 (0.01) | 2.066e-03 | 0.996 | pass | pass | pass |
| periodic_state | f0 | 6 | -8.391760341e-03 | -8.391758427e-03 | 1.639e-10 (1e-05) | 2.280e-07 | 5.719e-09 | 2.714e-05 (0.001) | 2.573e-04 | 1.000 | pass | pass | pass |
| periodic_mrt_tau | tau | 6 | -3.950964917e-04 | -3.950954706e-04 | 1.096e-09 (3e-05) | 2.585e-06 | 4.327e-09 | 7.689e-05 (0.03) | 1.814e-04 | 2.069 | pass | pass | pass |
| gemm_tau | tau | 6 | -2.815562895e-04 | -2.815537155e-04 | 1.474e-09 (1e-05) | 9.142e-06 | 5.125e-09 | 1.436e-03 (0.01) | 8.026e-04 | 2.289 | pass | pass | pass |
| gemm_cumulant_tau | tau | 6 | -3.353928477e-04 | -3.353931825e-04 | 4.667e-10 (1e-05) | 9.983e-07 | 3.621e-09 | 3.490e-04 (0.03) | 3.064e-03 | 1.105 | pass | pass | pass |
| inlet_ux | ux | 6 | 7.672605101e-03 | 7.672605105e-03 | 1.455e-11 (3e-06) | 5.450e-10 | 4.561e-09 | 4.820e-05 (0.01) | 2.117e-03 | 0.935 | pass | pass | pass |
| outlet_u_conv | u_conv | 6 | -6.710000876e-04 | -6.709997542e-04 | 1.509e-10 (1e-05) | 4.969e-07 | 6.587e-09 | 2.633e-03 (0.03) | 1.949e-02 | 1.426 | pass | pass | pass |
| sphere_radius | radius | 6 | 1.282428508e+00 | 1.282428145e+00 | 1.342e-11 (1e-05) | 2.828e-07 | 5.098e-07 | 4.989e-06 (0.01) | 2.836e-05 | 1.263 | pass | pass | pass |
| suboff_r_over_l | r_over_l | 4 | -1.129814893e+04 | -1.129815723e+04 | 6.110e-11 (1e-05) | 7.343e-07 | 2.539e-04 | 1.488e-05 (0.001) | 4.661e-05 | 0.999 | pass | pass | pass |
| suboff_r_over_l_legacy_map | r_over_l | 4 | -1.129814893e+04 | -1.129815820e+04 | 6.110e-11 (1e-05) | 8.207e-07 | 2.539e-04 | 1.496e-05 (0.001) | 4.652e-05 | 0.999 | pass | pass | pass |
| quadratic_toy | x | 0 | 6.800000000e+00 | 6.800000191e+00 | 1.045e-15 (0.1) | 2.805e-08 | 5.543e-08 | 2.077e-07 (0.1) | 4.076e-06 | 5.033 | info | info | info |
| periodic_tau_weak | tau | 6 | -4.880601474e-05 | -4.881165296e-05 | 3.075e-09 (1e-05) | 1.155e-04 | 2.575e-09 | 9.633e-03 (0.01) | 5.359e-03 | 3.277 | info | info | info |

| direction | delta | perturbed ad32 vs ad64 | AD32 gate flags | FD32 legacy-step rel | FD32 gate flags | FD32 best-sweep rel |
|---|---:|---:|---|---:|---|---:|
| periodic_tau | 0.03 | 2.999e-02 | yes | 2.712e-02 | yes | 1.248e-02 |
| periodic_tau | 0.01 | 9.988e-03 | yes | 7.856e-03 | no | 7.080e-03 |
| periodic_tau | 0.001 | 9.880e-04 | yes | 1.065e-03 | no | 8.012e-04 |
| periodic_tau | 0.0003 | 2.880e-04 | yes | 1.765e-03 | no | 1.019e-04 |
| periodic_tau | 1e-05 | 2.037e-06 | no | 2.056e-03 | no | 1.880e-04 |
| periodic_state | 0.03 | 3.000e-02 | yes | 2.888e-02 | yes | 2.571e-02 |
| periodic_state | 0.01 | 1.000e-02 | yes | 9.646e-03 | no | 6.413e-03 |
| periodic_state | 0.001 | 9.998e-04 | yes | 7.420e-04 | no | 2.111e-05 |
| periodic_state | 0.0003 | 2.998e-04 | yes | 4.272e-05 | no | 1.777e-05 |
| periodic_state | 1e-05 | 9.772e-06 | no | 2.473e-04 | no | 3.472e-05 |
| periodic_mrt_tau | 0.03 | 3.000e-02 | yes | 2.930e-02 | yes | 1.619e-03 |
| periodic_mrt_tau | 0.01 | 9.997e-03 | yes | 1.008e-02 | yes | 1.619e-03 |
| periodic_mrt_tau | 0.001 | 9.974e-04 | yes | 1.180e-03 | no | 1.076e-03 |
| periodic_mrt_tau | 0.0003 | 2.974e-04 | yes | 4.813e-04 | no | 3.768e-04 |
| periodic_mrt_tau | 1e-05 | 7.415e-06 | no | 1.914e-04 | no | 8.689e-05 |
| gemm_tau | 0.03 | 2.999e-02 | yes | 2.835e-02 | yes | 2.773e-02 |
| gemm_tau | 0.01 | 9.991e-03 | yes | 9.106e-03 | no | 8.480e-03 |
| gemm_tau | 0.001 | 9.908e-04 | yes | 1.972e-04 | no | 4.351e-04 |
| gemm_tau | 0.0003 | 2.909e-04 | yes | 5.024e-04 | no | 1.135e-03 |
| gemm_tau | 1e-05 | 8.578e-07 | no | 7.926e-04 | no | 1.426e-03 |
| gemm_cumulant_tau | 0.03 | 3.000e-02 | yes | 2.615e-02 | yes | 1.097e-02 |
| gemm_cumulant_tau | 0.01 | 1.000e-02 | yes | 6.868e-03 | no | 1.025e-02 |
| gemm_cumulant_tau | 0.001 | 1.001e-03 | yes | 2.062e-03 | no | 1.348e-03 |
| gemm_cumulant_tau | 0.0003 | 3.010e-04 | yes | 2.763e-03 | no | 6.488e-04 |
| gemm_cumulant_tau | 1e-05 | 1.100e-05 | no | 3.054e-03 | no | 3.590e-04 |
| inlet_ux | 0.03 | 3.000e-02 | yes | 3.118e-02 | yes | 1.703e-03 |
| inlet_ux | 0.01 | 1.000e-02 | yes | 1.200e-02 | yes | 1.108e-03 |
| inlet_ux | 0.001 | 1.000e-03 | yes | 3.114e-03 | no | 2.059e-04 |
| inlet_ux | 0.0003 | 3.000e-04 | yes | 2.416e-03 | no | 1.863e-04 |
| inlet_ux | 1e-05 | 1.000e-05 | no | 2.127e-03 | no | 5.820e-05 |
| outlet_u_conv | 0.03 | 3.000e-02 | yes | 1.020e-02 | yes | 7.284e-03 |
| outlet_u_conv | 0.01 | 9.999e-03 | yes | 9.395e-03 | no | 4.377e-03 |
| outlet_u_conv | 0.001 | 9.995e-04 | yes | 1.847e-02 | yes | 2.044e-03 |
| outlet_u_conv | 0.0003 | 2.995e-04 | yes | 1.918e-02 | yes | 2.745e-03 |
| outlet_u_conv | 1e-05 | 9.503e-06 | no | 1.948e-02 | yes | 2.643e-03 |
| sphere_radius | 0.03 | 3.000e-02 | yes | 2.910e-02 | yes | 7.267e-03 |
| sphere_radius | 0.01 | 1.000e-02 | yes | 9.873e-03 | no | 1.198e-04 |
| sphere_radius | 0.001 | 9.997e-04 | yes | 9.707e-04 | no | 8.864e-04 |
| sphere_radius | 0.0003 | 2.997e-04 | yes | 2.716e-04 | no | 1.872e-04 |
| sphere_radius | 1e-05 | 9.717e-06 | no | 1.836e-05 | no | 1.499e-05 |
| suboff_r_over_l | 0.03 | 3.000e-02 | yes | 2.908e-02 | yes | 1.931e-02 |
| suboff_r_over_l | 0.01 | 1.000e-02 | yes | 9.855e-03 | no | 1.128e-04 |
| suboff_r_over_l | 0.001 | 1.001e-03 | yes | 9.524e-04 | no | 8.291e-05 |
| suboff_r_over_l | 0.0003 | 3.007e-04 | yes | 2.533e-04 | no | 2.338e-04 |
| suboff_r_over_l | 1e-05 | 1.073e-05 | no | 3.661e-05 | no | 8.887e-06 |
| suboff_r_over_l_legacy_map | 0.03 | 3.000e-02 | yes | 2.908e-02 | yes | 1.931e-02 |
| suboff_r_over_l_legacy_map | 0.01 | 1.000e-02 | yes | 9.855e-03 | no | 1.127e-04 |
| suboff_r_over_l_legacy_map | 0.001 | 1.001e-03 | yes | 9.525e-04 | no | 8.300e-05 |
| suboff_r_over_l_legacy_map | 0.0003 | 3.008e-04 | yes | 2.534e-04 | no | 2.339e-04 |
| suboff_r_over_l_legacy_map | 1e-05 | 1.082e-05 | no | 3.652e-05 | no | 8.800e-06 |

verdict PASS; gated directions 10; G1 10/10 (max 3.784e-09); G2 10/10 (max 1.204e-05); G3 110/110 points (max ratio 2.289); measured-only floor 110/110 (max ratio 2.288); full floor 110/110 (max ratio 2.282); AD32 gate catches 30/30; FD32 gate misses 18/20 all directions, 18/18 calibrated (1 saturated), 20/20 best-over-sweep; FD32 gate flags the 3e-2 defect 10/10
