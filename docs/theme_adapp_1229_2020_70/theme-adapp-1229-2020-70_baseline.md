# theme-adapp-1229-2020-70: hard-mask contract evidence

- Mode: `baseline`
- Schema: `tensorlbm.hard_mask_contract.v1`
- Invalid-mask cases: 54
- Rejected: 15
- Accepted: 39
- Contract errors: 0
- Bitwise valid-mask parity: 4/4
- Maximum AD/FD relative error: 4.8634917266853894e-08

## Invalid masks

| Collision | Mask | Rejected | Contract error | Detail |
|---|---|---:|---:|---|
| bgk | float_binary | False | False | accepted |
| bgk | float_soft | False | False | accepted |
| bgk | float_nan | False | False | accepted |
| bgk | float_pos_inf | False | False | accepted |
| bgk | float_neg_inf | False | False | accepted |
| bgk | float_negative | False | False | accepted |
| bgk | float_above_one | False | False | accepted |
| bgk | integer_binary | False | False | accepted |
| bgk | complex_binary | False | False | accepted |
| bgk | wrong_rank_2d | True | False | not enough values to unpack (expected 3, got 2) |
| bgk | wrong_rank_4d | True | False | too many values to unpack (expected 3) |
| bgk | scalar | True | False | not enough values to unpack (expected 3, got 0) |
| bgk | wrong_shape_larger | False | False | accepted |
| bgk | broadcast_z | False | False | accepted |
| bgk | broadcast_y | False | False | accepted |
| bgk | broadcast_x | False | False | accepted |
| bgk | cross_device_meta | True | False | Tensor.item() cannot be called on meta tensors |
| bgk | non_tensor_list | True | False | 'list' object has no attribute 'to' |
| mrt | float_binary | False | False | accepted |
| mrt | float_soft | False | False | accepted |
| mrt | float_nan | False | False | accepted |
| mrt | float_pos_inf | False | False | accepted |
| mrt | float_neg_inf | False | False | accepted |
| mrt | float_negative | False | False | accepted |
| mrt | float_above_one | False | False | accepted |
| mrt | integer_binary | False | False | accepted |
| mrt | complex_binary | False | False | accepted |
| mrt | wrong_rank_2d | True | False | not enough values to unpack (expected 3, got 2) |
| mrt | wrong_rank_4d | True | False | too many values to unpack (expected 3) |
| mrt | scalar | True | False | not enough values to unpack (expected 3, got 0) |
| mrt | wrong_shape_larger | False | False | accepted |
| mrt | broadcast_z | False | False | accepted |
| mrt | broadcast_y | False | False | accepted |
| mrt | broadcast_x | False | False | accepted |
| mrt | cross_device_meta | True | False | Tensor.item() cannot be called on meta tensors |
| mrt | non_tensor_list | True | False | 'list' object has no attribute 'to' |
| cumulant | float_binary | False | False | accepted |
| cumulant | float_soft | False | False | accepted |
| cumulant | float_nan | False | False | accepted |
| cumulant | float_pos_inf | False | False | accepted |
| cumulant | float_neg_inf | False | False | accepted |
| cumulant | float_negative | False | False | accepted |
| cumulant | float_above_one | False | False | accepted |
| cumulant | integer_binary | False | False | accepted |
| cumulant | complex_binary | False | False | accepted |
| cumulant | wrong_rank_2d | True | False | not enough values to unpack (expected 3, got 2) |
| cumulant | wrong_rank_4d | True | False | too many values to unpack (expected 3) |
| cumulant | scalar | True | False | not enough values to unpack (expected 3, got 0) |
| cumulant | wrong_shape_larger | False | False | accepted |
| cumulant | broadcast_z | False | False | accepted |
| cumulant | broadcast_y | False | False | accepted |
| cumulant | broadcast_x | False | False | accepted |
| cumulant | cross_device_meta | True | False | Tensor.item() cannot be called on meta tensors |
| cumulant | non_tensor_list | True | False | 'list' object has no attribute 'to' |

## Valid-mask parity

| Collision | Form | Steps | Bitwise equal | Max abs |
|---|---|---:|---:|---:|
| bgk | split | 2 | True | 0 |
| bgk | packed | 2 | True | 0 |
| mrt | split | 2 | True | 0 |
| cumulant | split | 2 | True | 0 |

## AD versus centered finite difference

| Collision | Form | tau rel | weight rel | tau finite | weight finite |
|---|---|---:|---:|---:|---:|
| bgk | split | 4.8634917266853894e-08 | 1.4574897096049638e-09 | True | True |
| bgk | packed | 4.8632099362410375e-08 | 3.5990082794755937e-09 | True | True |
| mrt | split | 3.3239612783853796e-10 | 3.9976787831372629e-09 | True | True |
| cumulant | split | 9.573227665506832e-10 | 9.1180565569310845e-10 | True | True |
