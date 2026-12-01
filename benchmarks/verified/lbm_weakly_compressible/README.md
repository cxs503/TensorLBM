# Weak-compressibility verification (P102W3-N05)

The [published report](../../../docs/verification/lbm_weakly_compressible.md)
describes the protocol and its recorded limitations. The case manifest links
the original raw records, the recorded gate verdicts and the figures.

To reassemble the archived records from the repository root, copy them to a
temporary output directory. This runs the original post-processing over all
15 tracked inputs and keeps the recorded benchmark files intact.

```sh
work=$(mktemp -d)
cp -R benchmarks/verified/lbm_weakly_compressible/raw "$work/raw"
python benchmarks/verified/lbm_weakly_compressible/run.py parallel --assemble-only --out "$work"
```

The cylinder run at Mach 0.05 is absent from the archive. Reassembly reports
the gap and retains the original mix of failed, unsupported and passed verdicts.
Use `--help` for the existing time-marching command options. The
[migration ledger](../../../docs/architecture/migrations/weakly-compressible-runner-handoff-2026-12-02.json)
records before-and-after CLI and output comparisons.
