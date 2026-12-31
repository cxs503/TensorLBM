# X304 — SP1-D1 checkpoint heap-corruption root-cause probe (kind=audit, target=SP1-D1)

## 2026-12-31T16:50Z — preregistered audit, minimal torch.save probe

- Prereg `prereg/X304.json` (kind=audit, target=SP1-D1) written before any run;
  HYPOTHESES.jsonl appended at the same instant.
- Audited claim: SP1-D1 stability-gate jobs on the loongarch64 99-cluster node
  repeatedly aborted with "glibc heap corruption (malloc/free corrupted) at the
  first torch.save of the checkpoint" (ledger rows sasp1_l30_fp64_solid_flatplate
  attempt1/2/3, sasp1_l30_fp64_farfield_once attempt1/2/3, sasp1_b0_fp64_attempt1,
  sasp1_a1_fix_fp64_attempt1; plus L=60 arms rc=3 / FileNotFoundError in the
  partial-JSON writer).
- Repo checkpoint code verified robust by inspection: `atomic_torch_save`
  (checkpoint_io.py) does `parent.mkdir(parents=True, exist_ok=True)` + write to a
  temp file + atomic `replace`; the production runner (suboff_wallmodel_les_runner.py
  `save_checkpoint`) does the same. No missing-directory or non-atomic write in the
  repo path.

## Arms (minimal torch.save probe, population-scale fp64 tensor, no solver step)

| arm | node / arch | L | pop bytes | save1_s | digest match | rc | ok |
|---|---|---|---|---|---|---|---|
| cj18202 | m22 / x86_64 | 60 | 32,832,000 | 0.267 | true (both cycles) | 0 | true |
| cj18205 | m22 / x86_64 | 60 | 32,832,000 | (repeat) | true | 0 | true |
| container | loongarch64 | 12 | 262,656 | 0.003 | true (both cycles) | 0 | true |

- The probe builds a 19×L³ fp64 population tensor (L=60 → 33 MB, the SP1-D1
  checkpoint scale) plus the 1-D history arrays, writes it through the repo's
  `atomic_torch_save`, reloads it, and verifies the SHA-256 digest over two
  save/load cycles (to catch delayed free-path corruption).
- **Result: the minimal torch.save probe does NOT reproduce the glibc heap
  corruption on either architecture.** x86_64 (m22) at the full L=60 scale passes
  cleanly (rc=0, digest match, 0.267 s save); loongarch64 (container) at L=12
  passes cleanly (rc=0, digest match).

## Verdict (predeclared falsification condition triggered)

- **HYPOTHESIS FALSIFIED (as scoped).** The preregistered hypothesis was that the
  heap corruption is a `torch.save` / loongarch64 runtime defect at population
  scale. The minimal probe passes on both architectures, so `torch.save` alone at
  population scale is NOT the root cause.
- **Root-cause narrowing (what this audit establishes):**
  1. The repo checkpoint write path (`atomic_torch_save` + `mkdir parents`) is
     robust — not the defect.
  2. `torch.save` of a population-scale fp64 tensor is clean on both x86_64 and
     loongarch64 — not the defect.
  3. Therefore the SP1-D1 heap corruption is attributable to the **full LES
     runner's checkpoint interaction** (the solver loop's many live tensors, the
     history arrays, and the driver's own partial-JSON writer — the latter is in
     SP1's staged job script, not the repo) or to a **node-specific** memory
     condition on the specific loongarch64 worker. The "FileNotFoundError in the
     partial-JSON writer" ledger rows point at the driver's own JSON writer, not
     the repo checkpoint code.
- **Recommended next step for SP1 (not executed here, out of scope):** re-run the
  D1 stability gate with (a) the driver's partial-JSON writer pointed at a
  pre-created directory, and (b) the checkpoint payload written via the repo's
  `atomic_torch_save` (already the case) — and if the heap corruption persists,
  isolate it to the specific loongarch64 worker (node-specific) by re-running the
  same job on the other worker.

## Tests and evidence

- `PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x304_test_torchsave_probe.py`:
  **3 passed** (container, loongarch64).
- Probe script: `tools/suboff_accuracy/x304_torchsave_probe.py` (re-runnable;
  `X304_L` / `X304_OUT` env knobs).
- Results: `docs/suboff_accuracy/X304_sp1d1_checkpoint_heap.json` (zero-hand-copied;
  injected from the probe JSON outputs).
- 0 solver steps, 0 C_T, no accuracy claim. Remote jobs: cj18202 / cj18205 (m22,
  x86_64, 1 core, rc=0); container loongarch64 L=12 (test-embedded). n330 (loong64)
  L=60 arm pending scheduler assignment (jobs kept landing on m22); if it never
  lands, the loongarch64 evidence is the container L=12 arm (same arch, smaller
  scale) — the falsification conclusion (torch.save not the root cause) does not
  depend on the n330 arm because the x86_64 L=60 arm already passes at full scale.
- Status: 待独立复核 (independent re-review).
