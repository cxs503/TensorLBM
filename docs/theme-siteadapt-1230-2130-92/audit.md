# T14 strict receipt adversarial audit

- Baseline false passes: 12/12
- Strict rejections: 12/12
- Strict crashes: 0
- Expected codes present: 12/12
- Historical receipt accepted: 1/1
- Legal controls accepted: 6/6

| mutation | severity | baseline | strict | expected code present |
|---|---|---|---|---|
| float_rc | HIGH | accepted | rejected | True |
| float_affinity | HIGH | accepted | rejected | True |
| float_mem_total | HIGH | accepted | rejected | True |
| naive_utc | HIGH | accepted | rejected | True |
| non_utc_offset | HIGH | accepted | rejected | True |
| float_stream_bytes | MEDIUM | accepted | rejected | True |
| extra_root_key | MEDIUM | accepted | rejected | True |
| extra_stream_key | MEDIUM | accepted | rejected | True |
| mem_gb_mismatch | HIGH | accepted | rejected | True |
| symlink_stdout | HIGH | accepted | rejected | True |
| hardlink_stdout | HIGH | accepted | rejected | True |
| shared_stream_file | MEDIUM | accepted | rejected | True |

The baseline is the existing T14 receipt validator.  The strict gate is the new single-link no-follow receipt validator.  Crashes are counted separately and never as passes.

Disposition: request changes to the permissive receipt path; independent review remains pending.
