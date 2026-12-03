# m29811 入库说明

本目录 = TensorAcademy 案例复算 R1（lbm-cavity-ghia-re100）的入库成果。
完整证据包（含三工况原始输出 run-*.json 与 runner 抽出件）在本地
artifacts/academy/lbm-cavity-ghia-re100/（按平台规定 artifacts/ 与 runs/ 不上 GitHub）。

- README.md 案例报告（命令/耗时/逐量对照/结论/失败模式）
- metrics.json 预注册阈值逐量判定（passed=false：Re=400 臂发散）
- log.txt 过程日志（含集群作业号 cj7169/cj7170/cj7171）
- analyze.py / make_figures.py / dump_field.py / build_report.py 复算与出图脚本
- figures/ 比较曲线 + 云图；curves/ 中线 CSV（computed 与 reference 两列）
- 报告 id=27102（v2 修正重发，取代 v1 id=27100；POST /tensor/reports，2026-12-03）
