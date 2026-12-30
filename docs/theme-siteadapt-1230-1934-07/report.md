# DONE — SUBOFF fast-path multiplier gate rejects 50/50 invalid cases; 200/200 CAD parity

## Selected task

```json
{
  "task_key": "theme-siteadapt-1230-1934-07",
  "theme": "SITE_ADAPT",
  "topic": "T16-residual / fast-path geometry multiplier contract",
  "title": "把 AD 几何乘子合同扩展到 SUBOFF fast CPU/dist 配置：复现 50/50 非法乘子在共享内存/worker 前被接受，改为构造期 fail-closed 并保持合法微型运行逐位中性",
  "accept": "预声明 50 类非法乘子旧路径 50/50 接受、新路径 50/50 在共享内存分配前拒绝；与 SuboffConfig 在 200 个确定性组合上接受/拒绝完全一致；6/6 合法控件通过且 L=4、1 步、P=1 微型运行 final/w/fx 联合 SHA256 与修复前 d52bac8e801b984dd4227e6e8964c36729e18e3b68bf08b30d18e4269826f6e9 逐位一致；pytest>=12 passed；一键 --check PASS；0 远端作业；全部新增文件 site_gate=[]",
  "repo": "TensorLBM",
  "scenario": "suboff",
  "serves": "pending-card: SUBOFF C_T 证据输入合同；移动非法几何配置逃逸率 50/50→0/50、合法控件数值漂移 0",
  "ts": "2026-12-30T19:41:10.755184+00:00"
}
```

## 1. Case background and parameters

The SUBOFF CPU and distributed fast paths accept geometry overrides through `mults`. Before this change, the parent configuration guard checked only that `mults` was a dictionary. Unknown keys, booleans, strings, non-finite or non-positive scalars, collapsed hull-segment layouts, and sail footprints outside the supported deck window could therefore reach shared-memory allocation and worker startup. Such inputs can silently select the mother geometry or produce nonphysical weights, which would invalidate downstream drag-coefficient evidence.

The tiny valid neutrality case uses `L=4`, one step, `P=1`, one thread, and `mults={"r_over_l": 0.06, "l_over_d_mult": 1.05, "nose_len_mult": 1.1}`. Its grid is `[19, 8, 8, 24]` for populations and `[8, 8, 24]` for the fluid weight.

## 2. Method

1. Froze a 50-class invalid inventory: six invalid values for each of the seven geometry multipliers, plus complex/string/None/vector/matrix/unknown-key cases and two combined-layout failures.
2. Reproduced the pre-fix behavior from source commit `8b5fd1bc53990d8ff82f6d69b3e32d4d09e28a84` and stored the raw result in `pre_fix.json`: 50/50 invalid classes were accepted.
3. Added a torch-free parent guard that validates names, real-scalar types, finite positivity, hull-node ordering, and the sail deck window, then stores a copied mapping.
4. Re-ran the same inventory through both `SuboffFastConfig` and `SuboffFastDistConfig`, including mutated-config checks with shared-memory, process-context, and process-group allocation replaced by sentinels.
5. Compared fast-path acceptance with `SuboffConfig` on 200 deterministic positive-real combinations (seed 1934): 87 accepted and 113 rejected by both.
6. Hashed the valid micro-run's final population, fluid weight, and force-history bytes before and after the change.

## 3. Results

| Quantity | Pre-fix | Post-fix | Required |
|---|---:|---:|---:|
| Invalid classes accepted | 50/50 | 0/50 | 0/50 |
| CPU invalid classes rejected before allocation | — | 50/50 | 50/50 |
| Distributed invalid classes rejected before allocation | — | 50/50 | 50/50 |
| Valid controls accepted | — | 6/6 | 6/6 |
| CAD/fast-path parity mismatches | — | 0/200 | 0/200 |
| Valid micro-run digest match | d52bac8e801b984dd4227e6e8964c36729e18e3b68bf08b30d18e4269826f6e9 | d52bac8e801b984dd4227e6e8964c36729e18e3b68bf08b30d18e4269826f6e9 | exact |

The valid micro-run remained finite (`true`) with `fx_last=1.3895349502563477`. The combined SHA-256 is unchanged, so the validation fix introduced zero bit-level drift in the exercised valid path.

## 4. Figures

No field plots or comparison curves are included. This task changes an input-contract gate and measures acceptance/rejection plus byte-level neutrality; it does not compute a new physical field or compare against an experimental drag coefficient. The raw JSON evidence and executable probe are the appropriate artifacts.

## 5. Notes and limitations

- The fast-path parent intentionally remains torch-free; tensor-valued multipliers are rejected here and remain supported by the differentiable AD path.
- The layout constants are duplicated to preserve that torch-free property. Tests pin every constant to `suboff_cad` and check 200-combination acceptance parity.
- The 200-case parity sweep covers positive-real physical-domain decisions; the separate 50-case inventory covers type and positivity failures.
- A combined distributed-plus-route pytest invocation displayed all 20 test dots but timed out during teardown at 120 s. Both constituent files subsequently exited cleanly on their own (14 and 6 passed).
- No remote compute was used. Independent engineering acceptance is still pending.

## 6. Error judgment

There is no experimental or literature reference in this task, so a physical error percentage and the question “is it <3%?” are not applicable. The relevant correctness comparisons are: invalid-configuration escape rate `50/50 → 0/50`, CAD parity mismatches `0/200`, and valid-path bit drift `0`. These are contract-correctness results, not a claim that SUBOFF `C_T` has been independently validated.

## Commands and evidence

- New contract tests: 110 passed, 0 failed, 0 skipped.
- Existing fast CPU/config tests: 117 passed.
- Existing GEMM route tests: 14 passed.
- Existing distributed fast-path tests: 6 passed.
- Strict evidence check under `python -O`: exit 0.
- Site gate: 8/8 scanned files returned `[]`.
- Raw evidence: `pre_fix.json`, `results.json`, `verdict.json`, `test_evidence.json`.

## Resource use

Wall time since CLAIMS registration at report generation: 585.2 s. Approximately 70 tool calls. Remote jobs: 0; remote node-hours: 0.

## Disposition

Implementation and executable evidence are complete. **Pending independent review.**
