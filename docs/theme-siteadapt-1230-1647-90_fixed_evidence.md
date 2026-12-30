# Blocked/affinity FP64 GEMM timed-output witness probe

- Witness supported: True
- Failure cases: 18
- Rejected: 18
- False accepts: 0
- Expected phase messages: 18
- Legal controls passed: 9/9
- Status: PASS

This probe is not a performance measurement.  It checks that a timed route
cannot retain a stale correct output after it stops writing.
