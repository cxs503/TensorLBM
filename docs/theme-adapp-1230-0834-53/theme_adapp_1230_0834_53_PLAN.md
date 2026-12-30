# T09 strict-gate adversarial audit plan

## Decision and hypothesis

Decision: determine whether the merged geometric-sensitivity evidence gate can be made strictly fail-closed for source provenance, JSON typing, and archive access without changing its numerical recomputation.

Hypothesis: the existing gate recomputes the finite-difference metrics correctly but accepts six material evidence mutations because it does not bind `source_commit` to Git blobs, accepts boolean/integer coercion in geometry metadata, and reads the referenced archive with permissive JSON and path handling.

## Predeclared mutations and thresholds

The audit will construct exactly these six mutations from the committed real evidence:

1. `source_commit_unbound`: replace the source commit with forty zeroes; the old gate must accept and the strict gate must reject.
2. `config_float_int_coercion`: replace `config.L` with integer `12`; the old gate must accept and the strict gate must reject.
3. `baseline_bool_coercion`: replace `parameters.baseline.sail_scale` with `true`; the old gate must accept and the strict gate must reject.
4. `archive_duplicate_keys`: reference an archive with a duplicate `ad_grads` key; the old gate must accept and the strict gate must reject.
5. `archive_symlink_escape`: reference a repository-relative symlink whose target is outside the repository root; the old gate must accept and the strict gate must reject.
6. `archive_numeric_string`: store one archived gradient as a numeric string; the old gate must accept and the strict gate must reject.

Acceptance thresholds: old-gate false accepts `6/6`; strict-gate rejects `6/6`; strict-gate failures on the unmodified committed evidence `0`; pytest at least `18` passed; CLI exit code `0` for real evidence and `1` for the source-commit mutation. Thresholds are not tuned after results are inspected.

## Controls and confounders

The unmodified committed evidence is the positive control. Numerical recomputation remains delegated to the existing gate so this audit isolates provenance, typing, and archive handling. Archive mutations use a temporary repository root containing the same referenced bytes; source verification is disabled only for those archive-isolation tests. The CLI always enables Git source verification.

Potential confounders are shallow Git history, platform-dependent path resolution, and Python JSON numeric coercion. The gate fails closed when the claimed commit or blob is unavailable, uses resolved-path containment, and rejects booleans before numeric conversion.

## Scope and limitations

This audit does not rerun the SUBOFF solver and does not claim that coherent fabrication of all raw losses can be detected from an evidence file alone. It does not establish mesh convergence, turbulence-model adequacy, or engineering accuracy. It protects the integrity and provenance of an existing numerical evidence bundle; independent engineering verification remains required.

## Budget

Container-only evidence checks and unit tests. No remote compute is requested.
