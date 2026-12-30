DONE — implementation complete, pending independent verification — 12/12 malformed delta baselines rejected

# Delta-baseline manifest integrity for artifact packs

## 1. 案例介绍

本单服务于 SUBOFF 生产算例的工件传输链。增量打包器用基线清单中的 `path -> md5` 判断哪些文件可以省略；如果基线清单损坏而被静默接受，已变更的力史、场快照或结果文件可能不进入增量包，进而破坏阻力误差预算的血缘。本单不运行流体求解器，几何与物理参数不适用；真实微算例包含 4 个当前文件、3 个基线文件、1 个已变更文件和 1 个新增文件。

| 项目 | 值 |
|---|---:|
| 预声明基线变异 | 12 |
| 真实生产打包器输出 | 是 |
| 远端机时 | 0 |

## 2. 方法

1. 用生产 `pack` 生成真实基线和当前工作树。
2. 预声明 12 类只改基线 JSON 的变异：缺哈希、陈旧哈希、计数错配、总字节错配、非法 MD5、重复路径、大小写冲突、非规范路径、父目录穿越、保留名、路径前缀冲突、额外顶层键。
3. 修复前直接调用生产 `_read_baseline` 与 `pack --baseline` 路径，记录假接受和变更文件漏打包。
4. 修复后复用现有独立严格清单校验器，校验 JSON 唯一键、UTF-8、大小上限、schema、路径、MD5、计数和规范 SHA-256；失败抛出带契约错误码的 `BaselineManifestError`。
5. 运行新增回归与既有工件套件，所有数字由 `before.json`、`after.json`、`test_evidence.json` 程序化注入。

## 3. 计算结果

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 畸形基线被接受 | 12/12 | 0/12 |
| 以预声明错误码拒绝 | 0/12 | 12/12 |
| 陈旧哈希错绑 MD5 导致变更文件漏打包 | true | false |
| 干净基线控件接受 | true | true |
| 干净 delta 包含变更件与新增件 | true | true |
| pytest 通过/失败/跳过 | — | 165/0/0 |

修复前复现：陈旧哈希基线把 `changed.txt` 的 MD5 错绑为当前值，生产路径仍生成只含 `new.txt` 的 delta。修复后同一探针在创建归档前以 `manifest_hash_mismatch` 拒绝。证据工具 SHA-256：`112ec257b6da6587a2222e9c96462a18ad62c9c5b2d74e7e27b5039a62362ef0`。

## 4. 结果图

本单是工件完整性缺陷修复，没有物理场量、解析解或文献曲线，因此不生成场量云图或性能曲线；上表即为原始 JSON 证据的程序化展示。`before.json` 与 `after.json` 保留每个变异的接受状态、错误类型和错误码，`pytest.txt` 保留完整测试输出。

## 5. 注意点

- 严格校验证明基线满足 schema-1 内部契约，不证明基线来源可信；来源真实性仍需外部血缘或签名机制。
- 本单不改变 delta 的删除语义，也不把增量清单升级为完整基线链；这些行为保持原有兼容性。
- 默认非严格解包路径未改动；既有 141 个工件测试全部保持通过。
- 未进行远端性能测量，不作墙上时间或吞吐承诺。

## 6. 误差判定与参考资格

参考为仓内 schema-1 清单契约，而非实验值；因此物理误差和「是否 <3%」不适用。契约指标为：12/12 预声明畸形基线被拒绝且错误码全匹配，干净控件接受，合法 delta 文件集合不变；pytest 165 passed、0 failed、0 skipped，退出码 0。执行者不自批工程可用，结论待独立复核。

## 复现与资源

- 证据：`python3 tools/theme-siteadapt-1230-1141-50_baseline_guard.py --label before --out docs/theme-siteadapt-1230-1141-50/before.json`（修复前，退出码 0）。
- 证据：`python3 tools/theme-siteadapt-1230-1141-50_baseline_guard.py --label after --out docs/theme-siteadapt-1230-1141-50/after.json`（退出码 0）。
- 检查：`python3 tools/theme-siteadapt-1230-1141-50_baseline_guard.py --check docs/theme-siteadapt-1230-1141-50/after.json`（退出码 0）。
- 测试：`PYTHONPATH=$PWD/src pytest -q tests/test_theme_siteadapt_1229_1538_54_artifact_pack.py tests/test_theme_siteadapt_1229_1640_93_artifact_unpack_symlink.py tests/test_theme_siteadapt_1229_1835_83_artifact_contract_audit.py tests/test_theme_siteadapt_1229_1912_19_strict_contract.py tests/test_theme_siteadapt_1229_2219_59_pack_source_guard.py tests/test_theme_siteadapt_1229_2353_26_archive_snapshot.py tests/test_theme_siteadapt_1230_0055_49_same_inode_guard.py tests/test_theme_siteadapt_1230_1141_50_baseline_guard.py`（退出码 0，4.26 s）。
- 资源：仅容器 CPU 微型文件与 pytest；远端作业 0，GPU 0。
- 完成度：已实测；待独立复核。
