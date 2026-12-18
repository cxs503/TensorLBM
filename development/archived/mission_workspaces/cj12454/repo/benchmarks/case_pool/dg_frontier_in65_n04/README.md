# IN65-N04 DG verification frontier

The [published report](../../../docs/IN65_N04_dg_frontier.md) records the
historical campaign, including its failed criteria. The four drivers here
cover the rotating cone and its regularity controls, manufactured
convection–diffusion, ideal and isothermal Sod, the limiter and the
mass-conservation ledger. The isothermal cross-check uses the tracked
[Sod reference profiles](../../verified/sod_shock_tube/profiles_nx2000.npz).

The original cluster JSON and figures are absent from the Git tree. The
[case manifest](benchmark_case.json) indexes an x86_64 CPU path-compatibility
replay of the reduced matrix. Its verdict uses the existing evaluator and
applies to that reduced matrix only. The
[migration ledger](../../../docs/architecture/migrations/dg-in65-n04-case-handoff-2026-12-02.json)
records source checksums and output comparisons.
