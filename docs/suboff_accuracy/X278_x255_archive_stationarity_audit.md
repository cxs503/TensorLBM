# X278 findings — independent audit of X255 archive stationarity review

## 2026-12-31T08:45:00+00:00 — preregistered audit complete; X255 conclusions CONFIRMED; protocol violation DISCLOSED

- Prereg `prereg/X278.json` (kind=audit, target=X255 archive stationarity review) written before any run; HYPOTHESES.jsonl appended.
- Remote gate: q_hpcapp PENDING 726 > 200 at work time => closed; 0 remote jobs, container micro-smoke only.
- Scope: independent replay of 4 archived force histories with X59+X124; re-run of X255's 22-mutation/4-control campaign; findings file content audit.

### 1. Archive stationarity results — CONFIRMED

| Run | Total steps | Warm-up FTT | Complete blocks | Stationary | Min additional | Legacy | Correction |
|---|---:|---:|---:|---|---:|---:|---:|
| S0-A1-G0 | 1200 | 0.600000 | 0 | false | 8800 | 8000 | 800 |
| S0-A1 | 1200 | 0.450000 | 0 | false | 12134 | 10667 | 1467 |
| S0-A3 | 1200 | 0.450000 | 0 | false | 12134 | 10667 | 1467 |
| S0-A5 | 1200 | 0.450000 | 0 | false | 12134 | 10667 | 1467 |

Summary: 0/4 stationary; legacy total 40001; protocol minimum total 45202; correction 5201.
**All values bit-exact vs X255_archive_stationarity_review.json.**

### 2. Mutation/control campaign — CONFIRMED

- Mutations: **22/22 rejected** (all predeclared mutations correctly rejected)
- Legal controls: **4/4 accepted** (canonical, runs_reversed, sources_reversed, both_reversed)
- **All results bit-exact vs X255_mutation_audit.json.**

### 3. Protocol violation — DISCLOSED

**X278-F1 (MEDIUM): X255 findings file (X255.md) does not contain archive stationarity review content.**

X255 preregistered an audit of X200's archive stationarity review (HYPOTHESES.jsonl entry at 2026-12-30T21:00:42Z). X255's HYPOTHESES update (2026-12-30T21:03:28Z) claims the audit was completed with specific numbers (4/4 non-stationary, protocol minima 8800/12134/12134/12134, correction +5201 steps, 22/22 mutations rejected, 4/4 legal controls accepted).

However, X255.md only covers the D3Q19 vs D3Q27 lattice sensitivity experiment. The archive stationarity review content is stored separately in:
- `docs/suboff_accuracy/X255_archive_stationarity_review.json`
- `docs/suboff_accuracy/X255_archive_stationarity_review.md`
- `docs/suboff_accuracy/X255_mutation_audit.json`

This is a protocol deviation: the preregistered audit target (X200 archive stationarity review) was not delivered as a findings subsection in X255.md. The archive audit results are in separate files, not in the lane's findings file.

### 4. X262 audit context

X262 audited X255's load_archive/validate_bundle contract (X262.md), confirming X255 rejects 11/11 mutations and accepts 8/8 legal controls. X262 did NOT independently verify the archive stationarity results (4/4 non-stationary, protocol minima corrections). X278 fills this gap.

### 5. Verification

- Independent X59+X124 replay: all 4 archives match X255 (stationary, min_additional, legacy, correction)
- X255 mutation campaign re-run: 22/22 rejected, 4/4 accepted (bit-exact)
- X255 findings file audit: archive stationarity content NOT in X255.md (only in X255_archive_stationarity_review.md)

### 6. Limitations

- No solver step, remote job, grid-convergence study, or experimental C_T comparison was run.
- Same-executor audit; different-model independent review remains pending.
- Results do not replace professional review or approval for ship safety.

### 7. Disposition

**APPROVE WITH NOTES** (X278-F1: protocol deviation noted). X255's archive stationarity conclusions are confirmed correct but were not delivered in the lane's findings file. The separate X255_archive_stationarity_review.md file contains the audit results.

