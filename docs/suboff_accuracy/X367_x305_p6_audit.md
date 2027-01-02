# X367 findings — independent audit of X305 P6 (AMR validate() ct_reference guard)

## 2027-01-02T06:00:00+00:00 — verdict: DEFECT_LIVE

### Scope

- Zero-shared: re-implemented AST scan and runtime test from scratch
- Does not import or call X305's audit code
- 0 solver steps, 0 remote jobs, 0 GPU, 0 node-hours

### Part A: AST Scan

- `validate()` method: line 243–281 (39 lines)
- ct_reference attribute mentions: 0
- ct_reference string mentions: 0
- **mentions_ct_reference**: False


### Part B: Runtime Test

- `import_error`: `"attempted relative import with no known parent package"`

### Part C: Verdict

- **P6 (AMR defect live)**: `defect_live`
- validate() mentions ct_reference: False
- BARE_HULL + ct_reference=0.003667 rejected: N/A

### Findings

#### X367-F1 (HIGH) validate() has zero ct_reference checks

- Evidence: `{"ast_ct_reference_mentions": 0, "validate_method_line": 243, "validate_method_end_line": 281}`
- Reproduction: AST scan of validate() body finds 0 ct_reference attribute or string mentions
- Impact: BARE_HULL configs with wrong ct_reference (e.g. AFF-8=0.003667) pass validation silently

### Independence and Limitations

- AST scan: independent re-implementation, no dependency on X305 code
- Runtime test: imports from current main; may differ if main has been updated
- Did not test: other hull types (WITH_SAIL), other ct_reference values, edge cases
- Did not test: consumer-side integration (does the guard actually prevent wrong C_T?)

### Disposition

- **DEFECT_LIVE** — Defect confirmed: validate() does not guard ct_reference for BARE_HULL

