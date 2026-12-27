# ADW32-1 remote job ledger (sanitized: no node names, accounts or paths)

All jobs requested one exclusive node (256 cores) and ran with 37 threads pinned to one NUMA domain; `waited_s` and `wall_s` are the values reported by the submission tool (wall_s is submit to finish, queue wait and run wall are not separated by the tool).

| job | request | timeout (s) | waited_s | wall_s | rc | outcome |
| --- | --- | --- | --- | --- | --- | --- |
| adw32_r1 | 256 cores, 200GB, x=job | 2400 | 211.3 | 241.6 | 1 | L=40 gemm finished (rows printed; the JSON was not written because the probe dumped only at the end), L=40 eager and L=60 killed by the kernel (rc 137) with memory bound to one NUMA domain |
| adw32_r2 | 256 cores, 200GB, x=job | 1800 | 1840.1 | 1870.6 | 130 | L=40 gemm (memory bound to the domain), L=40 eager and L=60 gemm (interleaved memory) saved as remote_L40.json, remote_L40_eager.json, remote_L60.json; L=60 eager interrupted by the time limit |
| adw32_r3 | 256 cores, 450GB, x=job | 1380 | n/a | n/a | n/a | queued 28 min without starting (no node time used), terminated by hand to stay inside the budget |
| adw32_r4 | 256 cores, 450GB, x=job | 1300 | n/a | n/a | n/a | queued 25 min without starting (450 GB request), terminated by hand; no node time used |
| adw32_r5 | 256 cores, 300GB, x=job | 1300 | 1327.0 | 1357.9 | 130 | 300 GB request, started at once: L=60 eager (one finite-difference step, no timing loop, no legacy float64 rollout) and L=120 gemm with 4 steps; see the JSON evidence files |

Node time of the jobs that ran: 3470.1 s (0.96 node-hours) against a budget of 1 node-hour.
