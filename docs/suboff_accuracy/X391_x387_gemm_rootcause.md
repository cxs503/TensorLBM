# X391 findings — root-cause audit of the X387 GEMM fast-path divergence claim

Lane: X391 (kind=audit, target=X387 / m38126 GEMM fast-path equivalence audit).
Prereg: `prereg/X391.json` (written before any run; original predictions not rewritten).
Container-only: L=12, 50 steps, D3Q19, 0 remote jobs, 0 GPU, 0 node-hours.

## 2027-01-02T17:20:00Z — X387's fp64 2.26e+05 divergence is a harness artifact (uninitialized K), NOT an mm accumulation-order difference

**Headline:** the buffered `torch.mm(A, B, out=C)` and the new-tensor `C = torch.mm(A, B)` forms are **bitwise identical** (max_abs_diff = 0.0, both dtypes). With K properly initialized, the two arms of the X387-style chain are **bitwise identical** (max_rel_diff = 0.0). X387's large divergence is fully explained by an **uninitialized `K` tensor** (`torch.empty`) whose garbage differs between the two sequentially-run arms, amplified by chaotic dynamics on a random initial field. X387's conclusion that the GEMM fast path "requires compensated summation" is **falsified**.

### Predeclared gates vs measured

| Gate (prereg X391) | Predeclared | Measured | Met |
|---|---|---|---|
| E2 fp64 bitwise (mm identity) | max_abs_diff = 0 | P=0.0, M=0.0 (fp64 & fp32) | **YES** |
| E3 fixed-K max_rel_diff | ≤ 1e-15 | **0.0** (fp64 & fp32) | **YES** (exactly 0) |
| E4 control-K0 max_rel_diff | ≤ 1e-15 | **0.0** (fp64 & fp32) | **YES** (exactly 0) |
| E1 as-is large divergence | 1e4..1e6 band | **9.737e3** (fp64), NaN (fp32) | **PARTIAL** — see note |

**Honest deviation (E1 magnitude):** the as-is reproduction gave fp64 max_rel_diff = **9.737e3**, just below the predeclared 1e4 lower bound (X387 reported 2.26e5). This magnitude is allocator-state dependent (the garbage in `K = torch.empty` differs per process), so the exact value is not reproducible across processes; the qualitative reproduction (large divergence in fp64, NaN in fp32) holds. This does not affect the causal conclusion, which rests on E2/E3/E4 = exactly 0.0.

### Causal chain (four experiments)

| Exp | K init | K order | fp64 max_rel_diff | fp32 |
|---|---|---|---|---|
| E1 as-is (X387 verbatim) | `torch.empty` (garbage, differs per arm) | stale (consumed before update) | **9.737e3** | NaN |
| E2 mm identity (out= vs new tensor) | n/a | n/a | **0.0** (bitwise) | **0.0** (bitwise) |
| E3 fixed (production-faithful) | `torch.zeros` | updated before M-GEMM | **0.0** (bitwise) | **0.0** (bitwise) |
| E4 control (as-is structure) | `torch.zeros` (identical both arms) | stale | **0.0** (bitwise) | **0.0** (bitwise) |

- **E2** directly tests X387's stated mechanism ("buffered accumulates differently"): on identical inputs, `torch.mm(ker_P, f, out=C1)` vs `C2 = torch.mm(ker_P, f)` and the M-GEMM pair are **bitwise equal** (max_abs_diff = 0.0, `torch.equal` = True) in both fp64 and fp32. The accumulation-order mechanism is **refuted**.
- **E4** isolates the cause: keeping the as-is (stale-K) structure but initializing K to zero in both arms (identical initial state) collapses the divergence to **0.0**. So the stale-K ordering alone does not cause divergence — only the *uninitialized* K does.
- **E3** confirms the production-faithful form (K zero-initialized, updated before the M-GEMM, matching `suboff_fast_cpu.step`) is bitwise identical between the two mm forms.

### Why X387's harness diverged

X387's harness allocates `K = torch.empty(6, Nl)` and never initializes it; the two arms run sequentially in one process, so each arm's `torch.empty` reuses the caching-allocator pool with **different residual contents** (arm 2's K starts from arm 1's final K). The initial field is `torch.randn` (non-physical), so the collision dynamics are chaotic and amplify the differing initial K garbage into a large state difference after 50 steps. The force stayed stable (~4e-14 in X387) because the aggregate is less sensitive than the per-element relative metric on near-zero entries.

### Conclusion (reference-qualification wording, not an acceptance verdict)

- The production GEMM fast path (`suboff_fast_cpu` `_mm_out` chain) is **bitwise equivalent** to the new-tensor form at the GEMM level; no compensated summation or reordering is required for equivalence.
- X387's "PARTIAL FAIL / requires compensated summation" finding is a **harness artifact** and should not be cited as evidence against the GEMM fast path in the SP1 confirmation-run configuration.
- This audit does **not** independently re-verify the full production chain (soft geometry + boundaries + streaming) against the eager reference; it isolates the GEMM-level mechanism X387 claimed. Full-chain equivalence remains covered by the X365/X345/X293 audit line.

**Checks not run:** no full production-chain (soft geometry/boundaries/streaming) replay; no long-horizon (≫50 step) run; no GPU. E1 exact magnitude not reproducible across processes (allocator-dependent).

**Evidence:** `docs/suboff_accuracy/X391_x387_gemm_rootcause_results.json`, tool `tools/suboff_accuracy/x391_x387_gemm_rootcause.py` (re-runnable, container-only).

**Machine-time ledger:** 0 remote jobs; container wall clock ~seconds; 0 node-hours against the SUBOFF remote budget.
