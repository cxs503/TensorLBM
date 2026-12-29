# DONE — linalg_safe rejects 12/12 complex inputs with zero warnings; 97 tests pass

## Selected task

- Task key: `theme-siteadapt-1229-2138-23`
- Theme: `SITE_ADAPT`
- Topic: `T06-supplement (linalg_safe real-input contract)`
- Title: 加固 `linalg_safe` 实矩阵输入合同：复现复数矩阵被静默丢弃虚部后返回错误秩/逆，改为 fail-closed 并补对抗测试与可复跑证据。
- Acceptance: 修复前至少 2 类复数输入被静默接受且秩或逆错误；修复后至少 12 类复数/对象数组变体全部以 `ValueError` 拒绝且 0 条 `ComplexWarning`，合法实矩阵 FP32/FP64/整数输出逐位不变；无 LAPACK 子进程仍可导入 `solver3d`；新增 pytest 至少 12 项通过；一键 JSON 证据且全部新增/修改文件 `site_gate=[]`。

The mission identifier is intentionally omitted from this repository document.

## 1. Case and contract

`tensorlbm.linalg_safe` supplies the verified small-matrix rank and inverse helpers used to construct the D3Q19 MRT transform when a torch wheel has no LAPACK backend. The public helpers are real-matrix operations. Before this change, `_as_f64_matrix` coerced inputs directly to `float64`; NumPy emitted `ComplexWarning` and discarded imaginary parts.

Two concrete counterexamples were used:

| Input | Independent complex reference | Historical float64-cast behaviour |
|---|---|---|
| `diag([1j, 0])` | rank 1 | rank 0 |
| `[[1j]]` | inverse `[[-1j]]` | real cast is singular; inverse fails |

The affected contract is local to `rank_f64` and `inverse_f64`; no cross-repository API changes are introduced.

## 2. Method

1. Record the historical behaviour with a reproducible CLI that applies the old float64 cast before calling the public helpers.
2. Reject complex dtype arrays before conversion.
3. Reject object arrays whose elements are complex, preventing Python/NumPy complex scalars from being coerced with a different exception type.
4. Compare valid real inputs against the recorded pre-fix outputs exactly.
5. Re-run the no-LAPACK fresh-process import check for `solver3d`.

The predeclared decision rule was: all 12 complex variants must raise `ValueError` with zero warnings, all four valid real cases must remain bitwise identical, and the existing no-LAPACK import must still pass. Any valid-input drift or import failure would block the change.

## 3. Results

| Metric | Historical baseline | Fixed implementation |
|---|---:|---:|
| Complex variants rejected with `ValueError` and no warning | 0/12 | 12/12 |
| `ComplexWarning` count | 18 | 0 |
| Valid real cases bitwise identical to baseline | — | 4/4 |
| Fresh-process no-LAPACK `solver3d` import | pass | pass |
| Relevant pytest tests | — | 97 passed |

Raw evidence:

- `baseline.json`: historical reproduction, expected failing contract.
- `evidence.json`: fixed implementation, `passed=true`.
- `benchmarks/theme-siteadapt-1229-2138-23_linalg_real_contract.py`: one-click reproduction and baseline comparison.

## 4. Figure

No field plot is supplied because this is an input-contract defect with no physical field, geometry, or baseline curve. The relevant evidence is the tabular JSON record and executable tests; adding a contour plot would not test the contract.

## 5. Commands and test evidence

```text
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 benchmarks/theme-siteadapt-1229-2138-23_linalg_real_contract.py \
  --legacy-baseline --output docs/theme-siteadapt-1229-2138-23/baseline.json
# exit 2 (expected: historical contract failure)

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 benchmarks/theme-siteadapt-1229-2138-23_linalg_real_contract.py \
  --output docs/theme-siteadapt-1229-2138-23/evidence.json \
  --baseline docs/theme-siteadapt-1229-2138-23/baseline.json
# exit 0

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
pytest -q tests/test_theme-siteadapt-1229-2138-23_linalg_real_contract.py \
  tests/test_theme_siteadapt_1229_1533_39_linalg_safe.py \
  tests/test_theme_siteadapt_1229_2009_64_inverse_residual.py
# 70 passed

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
pytest -q tests/test_theme_siteadapt_1229_1902_10_rank_fallback.py
# 27 passed
```

## 6. Error judgment and limitations

The task is a software contract check, not a physical accuracy benchmark; a `<3%` physical-error criterion is therefore not applicable. The applicable error budget is binary: 0/12 accepted complex inputs, 0 warnings, and 0/4 valid-result changes. All three are satisfied.

Limitations:

- The check covers complex dtype arrays, Python complex sequences, and object arrays containing complex scalars. It does not attempt to define semantics for arbitrary custom numeric classes.
- The no-LAPACK check simulates unavailable LAPACK entry points in a fresh process; it is not a test of an independently built wheel.
- Review and reproduction were performed by the implementing agent. Independent review remains pending.

## Deduplication and resources

Checked the theme claim ledger, recent relevant commits, existing linalg tests, and open pull-request titles. Existing work covers pure-torch fallbacks, rank-threshold semantics, and two-sided inverse residuals; none covers complex-input rejection. This change is incremental and local.

Wall-clock time was approximately 6 minutes. No remote compute jobs were submitted. Tool-call count and final public-content scan results are recorded in the completion report.
