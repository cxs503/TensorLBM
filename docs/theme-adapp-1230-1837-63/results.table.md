# Public `band_plan` input contract

- Phase: `fixed`
- Source SHA256: `7bc68953e153d978f64ef0f26141fb907248409ded402aafb30899b0680618f4`
- Invalid inputs: 16
- Declared contract passes: 16/16
- Accepted or backend-leaking before the fix: 0
- Valid controls: 9/9 finite
- Maximum AD/FD relative error: 3.089e-09
- Pre-fix bitwise baseline match: True

## Invalid inputs

| Case | Accepted | Error | Contract |
|---|---:|---|---:|
| non_tensor | False | TypeError | True |
| ndim_2 | False | ValueError | True |
| ndim_4 | False | ValueError | True |
| zero_z | False | ValueError | True |
| zero_y | False | ValueError | True |
| zero_x | False | ValueError | True |
| bool_dtype | False | ValueError | True |
| int_dtype | False | ValueError | True |
| complex_dtype | False | ValueError | True |
| nan | False | ValueError | True |
| posinf | False | ValueError | True |
| neginf | False | ValueError | True |
| below_range | False | ValueError | True |
| above_range | False | ValueError | True |
| sparse_coo | False | ValueError | True |
| quantized | False | ValueError | True |

## Valid controls

| Case | Plan SHA256 | Forward SHA256 | AD/FD relative error |
|---|---|---|---:|
| empty_fp32 | 981263f848704a265fa57ef4ae446d786ae0862e5ad0dd26f3439e841a88244a | 0a503c8c3e2a6a210db139337ba6984561330a5f71398458b630d7aea736fc9c | - |
| empty_fp64 | 981263f848704a265fa57ef4ae446d786ae0862e5ad0dd26f3439e841a88244a | b1689194dfbd07120964c16ac1a4e2d66d1ecd26c5eb478ed8f3d2e1a61f8600 | - |
| mix_fp32 | f91ea5f5ecec160278f2e33ba894ed84cf9c38f7ae7466c502fa6cc7ff2f4cba | 6b5d670422f1aa99f58999e155a7cee874608cb7f88ea90bf6d8cb73dfd92676 | - |
| mix_fp64 | 0fc5519afd8a60b343068a52374bdf95582ae9dcd97005fda9c75402fc9b5f9a | 8afa412d5260d7bdc1575756b4f5290c699597154b860366373b6d0a672b167f | - |
| full_fp32 | 815074a396db661c40899127d5bc242a0187033f35851657bb4a4e5dbad40472 | 5f0c1f5e018de0ff70d47ff7b977e2c91a31c68e286d8dd41c4713ea4978311e | - |
| full_fp64 | ae666dc5cfba5ec91e10f3753c6eb7c53971f468853a2556af7d15430c3b905c | ccf2883c005cc4572688d3e2d8808086f780dc22423b06f0bc2ed5d72011c00d | - |
| mix_fp64_noncontiguous | 0fc5519afd8a60b343068a52374bdf95582ae9dcd97005fda9c75402fc9b5f9a | 8afa412d5260d7bdc1575756b4f5290c699597154b860366373b6d0a672b167f | - |
| mix_fp64_requires_grad | 0fc5519afd8a60b343068a52374bdf95582ae9dcd97005fda9c75402fc9b5f9a | 8afa412d5260d7bdc1575756b4f5290c699597154b860366373b6d0a672b167f | 3.089e-09 |
| full_fp64_requires_grad | ae666dc5cfba5ec91e10f3753c6eb7c53971f468853a2556af7d15430c3b905c | ccf2883c005cc4572688d3e2d8808086f780dc22423b06f0bc2ed5d72011c00d | 1.166e-09 |

Independent review is pending.
