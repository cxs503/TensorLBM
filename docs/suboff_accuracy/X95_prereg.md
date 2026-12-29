# X95 preregistration snapshot

```json
{
  "lane": "X95",
  "hypothesis": "X02 的标量定常诊断 helper 会把非有限、布尔、非实数、负数或越界诊断当作可比较数值；其中 NaN、布尔和部分负值/越界值会产生“定常”假通过，字符串/复数/容器会产生未捕获异常。独立严格参考门可全部拒绝且不改变真实表分类。",
  "predicted_sign": "X02 对无效输入要么假通过（定常），要么崩溃；严格参考门全部返回 INVALID。",
  "predicted_magnitude": "20 类无效输入中预计 11 类被 X02 判为定常、4 类崩溃、5 类被当作未定常接受；X02 显式拒绝 0/20；X95 严格门拒绝 20/20；20/20 合法控制与 26/26 真实行分类一致。",
  "distinguishing_experiment": "对同一组五项标量诊断分别调用未修改 X02 helper 与 X95 严格门；每个无效用例只注入一种缺陷，并回放 X02 已提交 26 行，区分潜在 helper 缺陷与真实表错误。",
  "falsification_condition": "若 X02 对任何无效用例显式返回 INVALID/拒绝，或 X95 严格门出现假接受/崩溃，或合法控制与真实行分类出现任一不一致，则相应预测证伪。",
  "planned_runs": [
    {
      "run_id": "x95_local_contract_audit_v1",
      "kind": "container deterministic function/JSON audit",
      "solver_steps": 0,
      "remote_jobs": 0
    },
    {
      "run_id": "x95_regression_v1",
      "kind": "container pytest",
      "solver_steps": 0,
      "remote_jobs": 0
    }
  ],
  "created_at": "2026-12-29T20:59:18.153957+00:00",
  "updates": [
    {
      "updated_at": "2026-12-29T21:03:26.710810+00:00",
      "kind": "metric_definition_and_observed_result",
      "metric_definition": "n_x02_invalid_accepted counts all non-crash invalid inputs (false steady plus mislabeled not stationary); the preregistered magnitude 5 refers to the mislabeled-not-stationary subset.",
      "observed": {
        "n_invalid_cases": 20,
        "n_x02_false_steady": 11,
        "n_x02_crashes": 4,
        "n_x02_invalid_not_stationary": 5,
        "n_x02_invalid_accepted_total": 16,
        "n_x95_rejections": 20,
        "n_legal_agreements": 20,
        "n_real_status_agreements": 26,
        "n_real_gate_agreements": 26
      },
      "deviation": "No deviation from the predeclared 11/4/5 magnitude after applying the metric definition above."
    },
    {
      "updated_at": "2026-12-29T21:04:08.830329+00:00",
      "kind": "final_regression",
      "observed": {
        "targeted_pytest_passed": 62,
        "related_x02_x95_passed": 75,
        "failed": 0,
        "evidence_check": "PASS"
      },
      "deviation": "Two additional malformed-artifact tests were added after the initial 60-test run; no acceptance threshold was changed."
    }
  ]
}
```
