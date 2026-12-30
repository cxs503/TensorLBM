# X164 — adversarial audit of the X160 X158-evidence gate

## Scope and independence

Target: `tools/suboff_accuracy/x160_x158_strict_gate_audit.py` at `46d2f32645798bdf5c74dde930e81534798ea7bc`.
The review reconstructs evidence reproduction, strict artifact typing, and protocol eligibility from source, then replays pinned inputs and synthetic histories. The executor shares the author's model family; independence is limited to separate implementation and raw-artifact replay.

No solver or remote job is used. This is a static evidence-contract audit, not a physical-accuracy result.

## Predeclared probes

- Current X160 `--check-evidence` rc: `1`.
- X160 false accepts: `10/10`.
- X160 FTT-CI false eligible: `1/1`.
- X160 dimension diagnostic defects: `1/1`.
- X164 strict rejections: `12/12`.
- Legal controls accepted: `4/4`.

| probe | X160 accepted/observed | X164 rejected | detail |
|---|---:|---:|---|
| `committed_prereg_hash_stale` | 1 | true | rc=1; recorded=0bd504723657; repo=0fada597035a; registered=f60b1a32db01 |
| `wrong_prereg_target_x157` | true | true | commit_null=False; prereg_null=False; blob_match=True |
| `missing_prereg` | true | true | commit_null=False; prereg_null=True; blob_match=True |
| `no_git_source_commit` | true | true | commit_null=True; prereg_null=False; blob_match=False |
| `uncommitted_target_drift` | true | true | commit_null=False; prereg_null=False; blob_match=False |
| `prereg_wrong_lane` | true | true | commit_null=False; prereg_null=False; blob_match=True |
| `prereg_empty_hypothesis` | true | true | commit_null=False; prereg_null=False; blob_match=True |
| `prereg_missing_predicted_magnitude` | true | true | commit_null=False; prereg_null=False; blob_match=True |
| `grid_shape_int_to_float` | true | true | benchmark_meta.grid_shape must contain strict positive integers |
| `anchor_speed_float_to_int` | true | true | benchmark_meta.anchor_speed_kn must be a strict finite float |
| `ftt_ci_false_eligible` | true | true | equal CI95=0.686045%; FTT CI95=1.498211% |
| `transposed_grid_flow_through` | true | true | X160 FTT=133.333333; X164 FTT=66.666667 |

## Legal controls

| control | X160 accepted | X164 accepted |
|---|---:|---:|
| `correct_prereg_git_bundle` | true | true |
| `strict_artifact_original` | true | true |
| `harmless_artifact_metadata` | true | true |
| `constant_stationary_protocol` | true | true |

## Severity-ranked findings

### X164-F1 — high

The committed X158-audit bundle is stale: its recorded preregistration hash matches neither the repository file nor the registered X158 preregistration, and X160 --check-evidence exits 1.

Remediation: Version the registered X158 preregistration with the evidence and require its pinned SHA-256 before reproduction.

### X164-F2 — high

After evidence regeneration, X160 accepts wrong or missing preregistration, null Git provenance, uncommitted target drift, and preregistration semantic drift.

Remediation: Require pinned preregistration/input/target hashes, a 40-hex commit, and a Git blob whose SHA-256 equals the recorded target hash.

### X164-F3 — medium

The X160 artifact gate accepts grid-shape int-to-float and anchor-speed float-to-int coercion through ordinary Python equality and numeric comparison.

Remediation: Require strict integer grid dimensions and strict finite floats for registered numeric metadata.

### X164-F4 — high

X160 protocol diagnostics use equal-sized blocks for CI95 and the maximum grid dimension for flow-through time; a synthetic history is falsely eligible with equal-block CI95 below 1% but FTT-block CI95 above 1%.

Remediation: Use the streamwise x dimension and complete flow-through-time blocks with at least eight blocks for CI95.

## Error judgment

No experimental C_T baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are predeclared probe rejection, legal-control acceptance, and strict evidence provenance.

## Limitations and checks not run

- No solver step, new force history, remote job, GPU job, concurrency, permission, rollback, or resource-exhaustion test was performed.
- No physical C_T accuracy or engineering acceptance is claimed; synthetic histories test protocol semantics only.
- No different-model or human independent review was performed.

## Overstated claims

- The 12 invalid probes are a predeclared adversarial sample, not a proof that all possible evidence attacks are covered.
- A strict evidence gate does not establish physical accuracy or engineering acceptance.

## Disposition

**Request changes** to X160 preregistration, provenance, type, and protocol contracts. Status: **待独立复核**.
