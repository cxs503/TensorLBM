# theme-siteadapt-1230-2018-37 — SME GEMM output-contract hardening

## 1. Case introduction
The preallocated-output variants `try_sme_f64_mm_out` and `try_sme_bf16_mm_out` hand raw pointers to a native GEMM.  The FP64 variant consumes FP64 inputs and writes FP64; the BF16 variant consumes BF16 inputs and writes FP32.  An output that shares storage with either input can be overwritten while the kernel is still reading that input.  The FP64 variant also accessed `out.shape` before checking that `out` was a tensor.

The contract probe uses `(M, K, N) = (2, 4, 2)`.  This is a backend correctness task serving `infra-for:suboff`; it does not compute a ship observable.

## 2. Method
The pre-registered matrix contains:

- 8 storage-alias cases: full or shifted overlap, against A or X, for each of the two modules.
- 6 non-tensor outputs: `None`, a Python list, and a plain object, for each module.
- 8 valid controls: contiguous and non-contiguous input layouts, for each module.

An ABI dispatch probe records whether `library()` and the native entry point are called.  It returns success without reading or writing tensor memory.  Therefore the evidence is about dispatch and pointer aliasing only, not native numerical results.  The before bundle is bound to pre-fix source hashes; the after bundle is bound to the current source hashes and is reproduced byte-for-byte by the audit command.

## 3. Results
| metric | before | after |
|---|---:|---:|
| alias cases reaching the native entry point | 8/8 | 0/8 |
| alias cases rejected before `library()` | 0/8 | 8/8 |
| FP64 non-tensor outputs raising | 3/3 | 0/3 |
| all non-tensor outputs returning `False` | 3/6 | 6/6 |
| valid controls calling the native entry point once | 8/8 | 8/8 |

Focused and related pytest evidence: **186 passed, 29 skipped, 0 failed**.  The skipped tests require unavailable native SME runtime features.

## 4. Figure
No field cloud or physical comparison curve is produced because this task does not evaluate a flow field, resistance, or another physical observable.  The quantitative comparison is the contract table above; all entries are injected from the before/after JSON evidence.

## 5. Notes and limitations
- The ABI probe is a dispatch test double, not a replacement native kernel.  No SME numerical equivalence or performance result is claimed.
- The guard conservatively rejects any shared storage, including disjoint views of one allocation, matching the existing small-K output contract.
- Native SME runtime features were unavailable in the execution environment; hardware-gated tests were skipped rather than counted as passed.
- No remote compute or GPU job was used.

## 6. Error judgment and disposition
The reference qualification is the pre-fix source identity plus raw ABI call records, not experiment or literature.  The contract deviation changed from 8/8 aliased outputs reaching the native entry point to 0/8; FP64 non-tensor exceptions changed from 3/3 to 0/3; valid-control dispatch remained 8/8.  A physical error percentage and the `<3%` engineering criterion are not applicable because no physical observable is evaluated.

Disposition: implementation complete; independent verification pending（待独立复核）.
