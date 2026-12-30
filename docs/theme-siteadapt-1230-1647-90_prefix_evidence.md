# Blocked/affinity FP64 GEMM timed-output witness probe

- Witness supported: False
- Failure cases: 18
- Rejected: 0
- False accepts: 18
- Expected phase messages: 0
- Legal controls passed: 9/9
- Status: LEGACY_FALSE_ACCEPTS

This probe is not a performance measurement.  It checks that a timed route
cannot retain a stale correct output after it stops writing.
