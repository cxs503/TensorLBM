# T15 跟踪清单棘轮门（tracked-inventory hygiene ratchet）

task_key: `theme-siteadapt-1230-0947-98` · 场景映射 `infra-for:suboff` ·
serves: pending-card（SUBOFF 生产算例墙上时间的仓库体积/checkout 分量）

## 问题

仓内已有 **556 个**匹配重型模式的跟踪文件（282 .npz + 183 .dat + 61 .gz +
25 .npy + 3 .zip + 1 .stl + 1 .pt，合计 62.4 MB，最大
`models/suboff_v0.3.pt` 15.9 MB）。既有 T15 工件
（`theme-siteadapt-1229-2301-90` gitignore 探针审计、
`theme_siteadapt_1229_1922_24` 只读审计、`theme-siteadapt-1230-0742-24`
策略矩阵）只验证 **ignore 规则对合成探针路径生效**，没有任何 CI 门把
**真实跟踪清单**绑到冻结基线：未来任何提交 `git add` 一个 GB 级场快照
.npz 或大 .json，既有测试全绿。SUBOFF X 车道生产算例持续产出 GB 级场
快照，仓库体积直接放大每个生产作业的 clone/checkout setup 墙钟。

## 方案（棘轮语义，参照仓内 `tools/ci_ratchet.py` 先例）

1. `tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py`
   - 扫描 `git ls-files` 清单；重型判定 = 17 种后缀（legacy 12 +
     `.stl`/`.pkl`/`.pickle`/`.pt`/`.pth`）或位于 8 个快照目录名之下；
   - 与冻结 policy（path+size+sha256 逐条绑定）比对，4 类 findings：
     `new_heavy_tracked` / `allowlist_drift`（尺寸或哈希漂移）/
     `allowlist_stale` / `oversize_tracked`（任意后缀 >20 MB 硬顶）；
   - CLI：`--emit-policy` 显式重冻结、`--policy` 审计、`--report` 落盘。
2. `tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json`
   —— 当前 main 状态的冻结基线（556 条目）。
3. `tests/test_theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py`
   —— 活仓 0 findings + 6 类合成变异全 FAIL + 报告/策略篡改检测 +
   .gitignore 新后缀探针。
4. `.gitignore` 补 3 行：`*.stl` / `*.pkl` / `*.pickle`
   （加入既有 "Large generated arrays and archives" 段；`.pt`/`.pth`
   已在 "Model weights & heavy binaries" 段）。

## 实测结果（容器 CPU，2026-12-30）

- 活仓审计：`total_findings=0`，`heavy_tracked=556`，
  `allowlist_entries=556`，`tracked_entries=24443`（证据：
  `docs/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_evidence.json`）。
- 本单测试：`16 passed`（活仓 3 + 合成棘轮 7 + 校验器/策略 6）。
- 既有 T15 回归：`92 passed`（2301-90 / 1922-24 / 0742-24 三套，
  .gitignore 新增 3 行未破坏其探针计数断言）。
- 站点信息自检：5 个新增/修改文件 `scan_strict` 输出均为 `[]`。

## 复跑

```
python3 tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py \
  --policy tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json
python3 -m pytest tests/test_theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py -q
```

## 口径与局限

- 结论=偏差+参考资格说明：本门是**机器可裁的 CI 事实**（0 findings /
  变异必 FAIL），不是精度验证；工程验收待独立复核（异模型验证单）。
- 棘轮是"只减不增"：合法移除 grandfathered 文件需显式重冻结
  （`--emit-policy` + 新提交），不可静默。
- 20 MB 硬顶对任意后缀生效（含 .json 场转储）；556 个存量条目中最大
  15.9 MB，留有 4.1 MB 余量。
- 本单未做：GB 级真实场快照的端到端误入库演练（需远端作业，留给验证单）。
