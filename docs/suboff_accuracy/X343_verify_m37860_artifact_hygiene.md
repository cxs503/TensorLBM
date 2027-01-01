# X343 — 独立验证 m37860 T09 作业产物打包/解包工具

Task key: `theme-suboff-0101-1143-48` (lane X343). 验证对象 = 已合并
m37860（commit `dbbcbf497`）：`tools/theme-siteadapt-0101-1025-32_artifact_hygiene.py`
+ `tests/test_theme-siteadapt-0101-1025-32_artifact_hygiene.py`。commit message 自述
"implementation complete, **pending independent verification**"。本单为零共享独立验证
（只按工具公开 CLI 合同复算，不复用其测试代码）。0 求解器步、0 远端、0 GPU。

## 1 验证方法

独立脚本 `tools/theme-suboff-0101-1143-48_verify_m37860.py` 以子进程方式驱动目标工具
的 `pack`/`unpack` 子命令，执行 5 类探针 + 2 类边界探针。全部数字由脚本 JSON 行注入，
零手抄。

## 2 五类核心探针（全部 PASS）

| 探针 | 断言 | 实测 | 结果 |
|---|---|---|---|
| P1 round-trip | pack 含子目录 work/ → unpack → 每文件 md5 相等 | files_checked=3 bad=[] | PASS |
| P2 incremental | 改 1 + 删 1 后二次 pack，tar 只含变更文件，removed 记账 | tar2=['a/mod.txt'] removed=['a/del.txt'] unchanged=1 | PASS |
| P3 skip-large | >max_file_bytes 文件不进 tar/不 md5，进 skipped，变更被记账 | tar=['small.txt'] skipped=['big.bin'] skipped_changed=['big.bin'] | PASS |
| P4 path-escape | 手工 tar 含绝对路径成员 + `..` 成员，unpack 必须拒绝 | rc=1 rejected=True escaped=False（ValueError: unsafe path in tar: /etc/pwned） | PASS |
| P5 tamper-detect | 篡改 tar 内 1 字节 → unpack mismatch 且 exit 3 | rc=3 mismatch=['data.txt'] ok=False | PASS |

`all_pass=true, n_pass=5, n_total=5`，脚本 rc=0。

## 3 既有测试回归

`PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme-siteadapt-0101-1025-32_artifact_hygiene.py -q`
→ **8 passed, 1 warning**（第三方 anyio 弃用告警，与本工具无关），rc=0。

## 4 边界探针（安全语义核查）

- **symlink-in-tar**：手工构造含符号链接成员（安全名、无 `..`、非绝对路径名）的 tar。
  实测 `link_created=false`——`unpack` 只提取 `member.isfile()` 为真的常规文件，
  符号链接/目录/设备成员一律跳过。**无符号链接越界写**，设计安全。
- **symlink-in-work**：work/ 内含指向 work 外文件的符号链接。实测 tar 成员类型为
  SYMLINK（存链接本身，**不泄露目标内容**）；但 `scan_work` 用 `os.stat`/`md5_file`
  跟随链接，**目标文件的 md5 被记入 manifest**（`outside_secret_md5_in_manifest=true`）。
  属轻微信息泄漏（仅 md5 摘要，非内容），非阻塞缺陷。

## 5 结论（偏差 + 参考资格说明；禁「验证通过」）

- m37860 的 4 项核心主张（增量 pack / manifest+md5 / 跳过大文件 / 测试）在独立零共享
  复算下**全部成立**：5/5 探针 PASS，既有 8 测试 PASS。
- 解包安全门在 Python 3.11（无 `tar.extract(filter=)`）下回退到手工检查（绝对路径 +
  `..`），叠加「只提取常规文件」语义，**拒绝绝对路径/`..` 成员、不提取符号链接**，
  无越界写。
- 非阻塞观察 1 项：work/ 内符号链接指向外部文件时，外部文件 md5 摘要进入 manifest
  （内容不泄漏）。建议后续单把 `scan_work` 的 `os.stat`/`md5_file` 改为
  `os.lstat` + 拒绝非常规文件，或显式跳过符号链接。
- 参考资格：本单为容器内独立复算证据，**工程验收留给异模型验证单**；执行者不自批。

## 6 资源与证据

- 0 求解器步、0 远端作业、0 GPU、0 远端机时。
- 证据：本文件 + `tools/theme-suboff-0101-1143-48_verify_m37860.py`（可复跑，
  `python3 tools/theme-suboff-0101-1143-48_verify_m37860.py`，rc=0 当且仅当 5/5 PASS）。
- site_gate 严格扫描：新增 2 文件均 `[]`。
