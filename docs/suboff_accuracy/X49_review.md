# X49 adversarial self-review

## Reviewed identity

- Code: `cdc1e7c1686b837c8ac1caa49abd9b3ba0b2518e`
- Results payload SHA-256: `47767f6bb4ce89db5d60c3ddcb064c3354422a0daea70f28de633fda0fe6f89e`
- Verdict payload SHA-256: `fb05125a4453baa52972e52b91fe9c0803cd5b9f56a42ff10c72139f9a75221f`
- Audit payload SHA-256: `d32226878e4c8c4b164bc821d5b3e3282f3b894e9d2df88f22c85b9b7f0f3a91`

## Independence limitations

This is a self-review by the author, not an independent model or reviewer. The
reviewer shares the author's context and implementation assumptions. Raw source
artifacts and tests were inspected directly, but no external reproduction was
performed. Independent review remains pending.

## Scope and checks performed

- Read the task contract, frozen benchmark case, published results/verdict, raw
  solver artifacts, X46 stationarity evidence, and the complete X49 diff.
- Reconstructed the path: source validation -> reference lookup -> raw-series
  validation -> X46 stationarity assessment -> C_T/M1 recomputation -> S1
  adjudication -> deterministic candidate serialization.
- Ran the builder and checker twice and compared payload hashes.
- Ran 32 explicit X49 tests, including real-artifact reproduction, deterministic
  hashes, missing artifacts, nonfinite values, step gaps, noninteger steps,
  reference/grid tampering, published-result tampering, X46 tampering, saved
  candidate tampering, stationary/nonstationary counterexamples, and S1
  fail-closed adjudication.
- Ran the strict site-information scan on every new file; all returned `[]`.
- Ran `git diff --check`; no whitespace errors were reported.

## Findings

### 1. Major — G1/G2 are inherited, not regenerated

**Evidence:** `X49_stationarity_aware_verdict.json` marks both gates with
`provenance: inherited from published verdict; not recomputed by X49`.

**Impact:** The candidate is not a full replacement for the benchmark pipeline.
A corrupted published G1/G2 value would be inherited unless separately audited.

**Reproduction:** inspect `/criteria/G1_geometry/provenance` and
`/criteria/G2_reference_spread/provenance` in the candidate verdict.

**Disposition:** accepted for this scoped task because the decision studied is the
S1 addition and the current overall result is FAIL regardless. Remediation: a
follow-up integration should recompute G1/G2 or bind them to a separately verified
gate artifact.

### 2. Minor — new runs require an X46 control row

**Evidence:** `build_payloads` raises when a run ID is absent from the X46 evidence.

**Impact:** The tool is suitable for the frozen four-run audit but cannot ingest a
new run until a stationarity control row is added.

**Reproduction:** remove one `runs/<run_id>` entry from a copied X46 evidence file;
the builder exits with `missing X46 stationarity evidence`.

**Disposition:** non-blocking for this task. Remediation: make the control optional
for future runs while retaining a coverage check for audit mode.

### 3. Minor — candidate writes are not atomic

**Evidence:** `write_payloads` writes each final path directly.

**Impact:** A disk-full or permission failure could leave a mixed set of candidate
files. The checker detects the mismatch on the next invocation, but it does not
prevent partial persistence.

**Reproduction:** not executed; this is a code-path inference.

**Disposition:** non-blocking for a local evidence generator. Remediation: write to
temporary files and replace only after all serializations succeed.

### 4. Informational — concurrency and retry semantics are out of scope

The tool is a single-process deterministic generator with no network, queue, or
shared-state mutation. Concurrent writers to the same output directory are not
serialized. No concurrency test was run.

## Checks not run

- No solver step, field solution, or physical-accuracy validation.
- No remote compute or resource-exhaustion test.
- No independent reviewer or external reproduction.
- No full G1/G2 recomputation.
- No disk-full, permission-denied, or concurrent-writer fault injection.

## Overstated-claim check

The artifacts do not claim that the archived C_T values are physically accurate,
that the published benchmark files were modified, or that G1/G2 were regenerated.
The word FAIL is the benchmark verdict, not a tool-execution failure. No material
overstated claim was found within the declared scope.

## Disposition

**Approve with notes** for the scoped X49 candidate-generation and fail-closed S1
evidence task. Blocking correctness issues: none found. Independent review and
production integration remain pending.
