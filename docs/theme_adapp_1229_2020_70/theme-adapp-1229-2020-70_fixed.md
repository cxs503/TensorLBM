# theme-adapp-1229-2020-70: hard-mask contract evidence

- Mode: `fixed`
- Schema: `tensorlbm.hard_mask_contract.v1`
- Invalid-mask cases: 54
- Rejected: 54
- Accepted: 0
- Contract errors: 54
- Bitwise valid-mask parity: 4/4
- Maximum AD/FD relative error: 4.8634917266853894e-08

## Invalid masks

| Collision | Mask | Rejected | Contract error | Detail |
|---|---|---:|---:|---|
| bgk | float_binary | True | True | mask must have dtype torch.bool |
| bgk | float_soft | True | True | mask must have dtype torch.bool |
| bgk | float_nan | True | True | mask must have dtype torch.bool |
| bgk | float_pos_inf | True | True | mask must have dtype torch.bool |
| bgk | float_neg_inf | True | True | mask must have dtype torch.bool |
| bgk | float_negative | True | True | mask must have dtype torch.bool |
| bgk | float_above_one | True | True | mask must have dtype torch.bool |
| bgk | integer_binary | True | True | mask must have dtype torch.bool |
| bgk | complex_binary | True | True | mask must have dtype torch.bool |
| bgk | wrong_rank_2d | True | True | mask must have shape (4, 4, 4) |
| bgk | wrong_rank_4d | True | True | mask must have shape (4, 4, 4) |
| bgk | scalar | True | True | mask must have shape (4, 4, 4) |
| bgk | wrong_shape_larger | True | True | mask must have shape (4, 4, 4) |
| bgk | broadcast_z | True | True | mask must have shape (4, 4, 4) |
| bgk | broadcast_y | True | True | mask must have shape (4, 4, 4) |
| bgk | broadcast_x | True | True | mask must have shape (4, 4, 4) |
| bgk | cross_device_meta | True | True | mask must be on the same device as f |
| bgk | non_tensor_list | True | True | mask must be a boolean torch.Tensor |
| mrt | float_binary | True | True | mask must have dtype torch.bool |
| mrt | float_soft | True | True | mask must have dtype torch.bool |
| mrt | float_nan | True | True | mask must have dtype torch.bool |
| mrt | float_pos_inf | True | True | mask must have dtype torch.bool |
| mrt | float_neg_inf | True | True | mask must have dtype torch.bool |
| mrt | float_negative | True | True | mask must have dtype torch.bool |
| mrt | float_above_one | True | True | mask must have dtype torch.bool |
| mrt | integer_binary | True | True | mask must have dtype torch.bool |
| mrt | complex_binary | True | True | mask must have dtype torch.bool |
| mrt | wrong_rank_2d | True | True | mask must have shape (4, 4, 4) |
| mrt | wrong_rank_4d | True | True | mask must have shape (4, 4, 4) |
| mrt | scalar | True | True | mask must have shape (4, 4, 4) |
| mrt | wrong_shape_larger | True | True | mask must have shape (4, 4, 4) |
| mrt | broadcast_z | True | True | mask must have shape (4, 4, 4) |
| mrt | broadcast_y | True | True | mask must have shape (4, 4, 4) |
| mrt | broadcast_x | True | True | mask must have shape (4, 4, 4) |
| mrt | cross_device_meta | True | True | mask must be on the same device as f |
| mrt | non_tensor_list | True | True | mask must be a boolean torch.Tensor |
| cumulant | float_binary | True | True | mask must have dtype torch.bool |
| cumulant | float_soft | True | True | mask must have dtype torch.bool |
| cumulant | float_nan | True | True | mask must have dtype torch.bool |
| cumulant | float_pos_inf | True | True | mask must have dtype torch.bool |
| cumulant | float_neg_inf | True | True | mask must have dtype torch.bool |
| cumulant | float_negative | True | True | mask must have dtype torch.bool |
| cumulant | float_above_one | True | True | mask must have dtype torch.bool |
| cumulant | integer_binary | True | True | mask must have dtype torch.bool |
| cumulant | complex_binary | True | True | mask must have dtype torch.bool |
| cumulant | wrong_rank_2d | True | True | mask must have shape (4, 4, 4) |
| cumulant | wrong_rank_4d | True | True | mask must have shape (4, 4, 4) |
| cumulant | scalar | True | True | mask must have shape (4, 4, 4) |
| cumulant | wrong_shape_larger | True | True | mask must have shape (4, 4, 4) |
| cumulant | broadcast_z | True | True | mask must have shape (4, 4, 4) |
| cumulant | broadcast_y | True | True | mask must have shape (4, 4, 4) |
| cumulant | broadcast_x | True | True | mask must have shape (4, 4, 4) |
| cumulant | cross_device_meta | True | True | mask must be on the same device as f |
| cumulant | non_tensor_list | True | True | mask must be a boolean torch.Tensor |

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
