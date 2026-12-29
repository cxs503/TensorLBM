# X99 — X15 zero-data timeout root-cause audit

## Scope and method

Container-only forensic audit of three sanitized adapter reports, three fetched script archives, the X15 sweep driver, and a real local process-tree probe. No solver run and no remote job were performed. Raw identifiers and site paths are discarded; SHA-256 values bind the sanitized fields to the inspected artifacts.

## Results

| metric | value |
|---|---:|
| records | 3 |
| watchdog overhead (s) | 584.113690, 584.804676, 584.963008 |
| overhead span (s) | 0.849318 |
| records without execution evidence | 3 |
| all outputs empty | True |
| all archives contain only job.sh | True |
| sequential timeout ceilings (s) | 12000, 10400, 8000 |
| all ceilings exceed watchdog | True |
| descendant-pipe trials over threshold | 0/3 |
| control trials under 1 s | 3/3 |
| pipe-hang prediction | FALSIFIED |
| completion disposition | INCOMPLETE |
| fail-closed mutations | 12/12 |

## Severity-ranked findings

- **X99-F1 [HIGH; CONFIRMED]** The bundle has no execution evidence; an inner case-timeout root cause is unsupported.
- **X99-F2 [HIGH; WITHHELD]** The exact scheduler cause cannot be recovered because no explicit scheduler reason is present.
- **X99-F3 [MEDIUM; CONFIRMED]** Outer watchdog overhead is approximately 585 seconds with sub-second span.
- **X99-F4 [HIGH; FALSIFIED]** The predicted descendant-pipe hang is not supported by the real process-tree probe.
- **X99-F5 [MEDIUM; CONFIRMED]** case_count*case_timeout is a nominal sequential ceiling, not a lower bound; it exceeds each watchdog.
- **X99-F6 [HIGH; CONFIRMED]** Timeout-path reports omit rc/waited_s/wall_s and cannot pass a completion gate.

## Causal-claim gate

| claim | disposition | reason |
|---|---|---|
| `inner_case_timeout` | REJECTED | no solver-stage timeout/execution evidence |
| `pipe_hold_hang` | REJECTED | 0 descendant trials exceeded the preregistered threshold |
| `queue_timeout` | WITHHELD | no explicit scheduler reason; queue cause is not independently recoverable |
| `fixed_outer_overhead` | ACCEPTED | overhead span=0.849318s; all adapter watchdog=True |
| `sequential_budget_lower_bound` | REJECTED | case_count*case_timeout is a nominal sequential ceiling, not a lower bound |
| `sequential_budget_ceiling` | ACCEPTED | arithmetic ceiling only; it does not prove any case started |
| `completion_pass` | REJECTED | completion evidence incomplete |

## Interpretation and limits

The evidence supports **no execution evidence**, not a recovered scheduler root cause. The dynamic probe falsifies the specific descendant-pipe hang prediction on the recorded POSIX Python environment. The arithmetic product of case count and per-case timeout is a nominal ceiling; it must not be called a lower bound and does not prove that any case started.

No physical C_T was produced. Therefore the experimental-reference error and the `<3%` accuracy question are not applicable to this audit; no accuracy pass is claimed.

## Checks not run

- No remote job was submitted and no scheduler state was queried after termination.
- No production SUBOFF case was run; stationarity and the protocol section 4 triple are not applicable.
- No claim is made about Python implementations other than the recorded probe environment.

## Independence limitations

- Executor self-audit; independent review remains pending.
- Static values were inspected before dynamic preregistration; the dynamic prediction was frozen before reproduction.
- No solver step, physical C_T, or experimental accuracy comparison was performed.
- The process-tree probe characterizes the current POSIX Python behavior only.

## Disposition and remediation

**REQUEST_CHANGES_TO_X15_ROOT_CAUSE_WORDING**

- Replace the inner-case-timeout attribution with no-execution-evidence plus WITHHELD scheduler cause.
- Record rc, waited_s, wall_s, scheduler reason, and artifact list on every timeout path.
- Use a one-case timing probe before scheduling a multi-case sweep.

Independent review remains pending.
