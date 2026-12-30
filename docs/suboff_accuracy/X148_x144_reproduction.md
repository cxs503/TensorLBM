# X144 — direct SUBOFF checkpoint continuity and configuration audit

## 1. Case and contract

This is a software-restart audit, not a physical resistance validation. The frozen contract is: a continuous 40-step direct SUBOFF run must match checkpoint/resume splits at steps 7, 13, and 20 bitwise; physically equivalent outlet-sponge settings must not be rejected; a real mismatch must be rejected.

- Grid: `[12, 12, 32]` (z, y, x), hull length 12 lu.
- Boundary tested: `projected_wall`; 40 steps; CPU micro-case.
- Reference claim: none for physical C_T; metrics are state continuity and configuration gating.

## 2. Method

The audit runs the checked-in direct example in fresh subprocesses, saves the v4 checkpoint, resumes in a second process, and recursively compares every saved tensor with dtype/layout and bitwise checks. Volatile timing/path fields are removed before comparison. A strict reference guard canonicalizes the effective outlet sponge width and then applies type-strict comparison.

## 3. Results

| Continuity case | Checkpoint bitwise | Output bitwise | Max abs diff |
|---|---:|---:|---:|
| continuous_40_vs_7_plus_33 | True | True | 0.0 |
| continuous_40_vs_13_plus_27 | True | True | 0.0 |
| continuous_40_vs_20_plus_20 | True | True | 0.0 |

| Configuration probe | Existing guard | Strict guard | Physical mask relation |
|---|---|---|---|
| outlet 0 → 2 (equivalent) | allowed=False | allowed=True | bitwise_equal=True |
| outlet 0 → 4 (mismatch) | allowed=False | allowed=False | bitwise_equal=False |

Summary: 3/3 continuity cases bitwise equal; 1 equivalent false rejection; 0 true-mismatch false accepts.

## 4. Findings and disposition

- **X144-F1 (medium)** — The checkpoint signature stores raw outlet_sponge_width although runtime uses outlet_sponge_width or sponge_width; physically equivalent 0 and 2 are rejected. Remediation: canonicalize outlet_sponge_width to outlet_sponge_width or sponge_width before signature comparison; retain strict type/key checks
- **X144-F2 (info)** — Same-configuration continuous and split runs are bitwise identical for all saved tensors and non-volatile result fields. Remediation: keep the split-run regression as a release gate

Disposition: **request_changes_to_checkpoint_signature_canonicalization**.

## 5. Limitations and checks not run

- BFL wall-model checkpoint continuity; a separate 40-step pilot failed before final checkpoint serialization with TypeError: Object of type Tensor is not JSON serializable
- GPU or remote-node checkpoint continuity
- physical C_T accuracy or stationarity; this is a software restart audit
- independent human or different-model review

## 6. Error judgment

No experimental C_T reference is applicable. The acceptance quantities are exact software invariants: zero state difference for same-configuration restarts, acceptance of the physically equivalent 0/2 configuration, and rejection of the physically different 0/4 configuration. The 0/2 false rejection is a confirmed defect; the continuity result is limited to the tested projected-wall micro-case.
