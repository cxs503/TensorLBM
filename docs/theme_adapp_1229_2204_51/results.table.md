# tensorlbm.adapp.full_vjp_fd.v1

- workload_count: 6
- direction_count: 15
- duration_s: 1.243476
- max_forward_relative_error: 6.750e-16
- max_fd_relative_error: 3.592e-08
- min_abs_ad: 1.887e-01
- min_negative_control_delta: 1.785e-03
- all_gates_passed: True

| workload | target | AD | central FD | relative error | nonzero | negative control | pass |
|---|---|---:|---:|---:|---|---:|---|
| eager_periodic | state | -1.107118523098e+00 | -1.107118521304e+00 | 1.620e-09 | True | 1.135e-02 | True |
| eager_periodic | tau | -1.886919823669e-01 | -1.886919802629e-01 | 1.115e-08 | True | 1.785e-03 | True |
| eager_soft | state | 4.041585434953e-01 | 4.041585404124e-01 | 7.628e-09 | True | 3.882e-03 | True |
| eager_soft | tau | 1.549879365451e+00 | 1.549879365292e+00 | 1.025e-10 | True | 1.572e-02 | True |
| eager_soft | weight | -8.363850737021e-01 | -8.363850740878e-01 | 4.611e-10 | True | 8.393e-03 | True |
| gemm_split_periodic | state | -1.107118523098e+00 | -1.107118518640e+00 | 4.027e-09 | True | 1.135e-02 | True |
| gemm_split_periodic | tau | -1.886919823669e-01 | -1.886919891447e-01 | 3.592e-08 | True | 1.785e-03 | True |
| gemm_split_soft | state | 4.041585434953e-01 | 4.041585430770e-01 | 1.035e-09 | True | 3.882e-03 | True |
| gemm_split_soft | tau | 1.549879365451e+00 | 1.549879364404e+00 | 6.756e-10 | True | 1.572e-02 | True |
| gemm_split_soft | weight | -8.363850737021e-01 | -8.363850731996e-01 | 6.008e-10 | True | 8.393e-03 | True |
| gemm_packed_periodic | state | -1.107118523098e+00 | -1.107118517751e+00 | 4.829e-09 | True | 1.135e-02 | True |
| gemm_packed_periodic | tau | -1.886919823669e-01 | -1.886919891447e-01 | 3.592e-08 | True | 1.785e-03 | True |
| gemm_packed_soft | state | 4.041585434953e-01 | 4.041585439651e-01 | 1.163e-09 | True | 3.882e-03 | True |
| gemm_packed_soft | tau | 1.549879365451e+00 | 1.549879364404e+00 | 6.756e-10 | True | 1.572e-02 | True |
| gemm_packed_soft | weight | -8.363850737021e-01 | -8.363850731996e-01 | 6.008e-10 | True | 8.393e-03 | True |
