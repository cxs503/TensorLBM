# H2 execution status and resource ledger

## Timeline

- Preregistration was written before any new remote run.
- The two wall-model endpoints were submitted first.
- Whole-node exclusive requests were rejected because the queue limit was exceeded; they were stopped before execution.
- Non-exclusive 592-core requests were also rejected by the same queue limit.
- Requests were reduced to 296 cores, P=16, 18 threads per rank, and 128GB. Run lengths were reduced only enough to preserve the frozen stationarity criteria and the 5400s per-job cap.
- At the latest check, every pending job under the account, including an unrelated 1-core job, reported the same account/queue allocation-limit message. H2 therefore kept only the two endpoint jobs queued and submitted no additional work.

## Current disposition

**Queue blocked at the account allocation limit; lane closed at 2026-12-29T17:22:19Z after more than two hours without a schedulable production job.** No new production solver step has returned. The last pending endpoint was canceled before closure. The archived evidence reanalysis, force-closure audit, preregistration, analysis tools, checkpoint tools, and provisional report are complete.

## Resource accounting

No completed H2 production job has contributed node-hours. Rejected or stopped submissions produced no solver readings and are not counted as runs. The block persisted for more than two hours, so the lane closed as BLOCKED under the task exit rule rather than fabricate a mechanism verdict.

## Evidence status

- Archived L=60 reanalysis: complete.
- Archived force-closure audit: complete.
- New L=60 ladder/control: blocked.
- New L=120 resolution point: blocked.
- New 3x-window point: blocked.
- Independent review: pending.
