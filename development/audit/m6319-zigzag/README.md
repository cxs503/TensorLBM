# Mission 6319 zig-zag report tooling

- [Historical payload builder](build_zz_report_6319.py) reads the benchmark result and its three figures.
- [Historical publisher](post_report_6319.py) expects the payload at `/tmp/report.json` and requires access to TensorPlatform.
- [Registered zig-zag case](../../../benchmarks/verified/maneuvering_zigzag/README.md)
- [Published verification report](../../../docs/maneuvering_zigzag_20261107.md)
- [Migration and compatibility checks](../../../docs/architecture/migrations/m6319-zigzag-toolchain-2026-12-09.json)

The original figure files are absent from the tracked tree. For the path check, the existing renderer rebuilt three figures in a temporary fixture directory using the genuine committed result. Both locations of the payload builder produced identical files. The publisher was checked statically and never contacted TensorPlatform.
