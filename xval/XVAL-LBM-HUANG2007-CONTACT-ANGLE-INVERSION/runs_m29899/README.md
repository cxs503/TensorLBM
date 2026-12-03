# m29899 运行工件（返修轮3，XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION）

- 作业：集群 cj7216（节点 n330，8 核，墙钟 8.8 min，rc=0）
- 命令（仓库根）：`PYTHONPATH=src python3 src/tensorlbm/contact_angle_inversion/validate.py`
- 配置：128x64 / R=15 / 8000 步/点 / 11 标定点（f_w 0.30-0.80）+ 4 hold-out 角（80/100/120/140）
- 结果：4/4 通过 15% 判据，最大误差 0.6361%（<3%）
- 文件：
  - `validation_result.json` — 入口命令直接写出的完整结果（calibration + test_results + summary）
  - `validate_stdout.txt` — 同次运行 stdout（VERDICT: PASS 行）
  - `field_snapshot_fw05241.npy` / `field_solid_fw05241.npy` / `field_meta_fw05241.json` — 2000 步松弛密度场快照（报告图 3 数据源；.pt 被 gitignore，故存 .npy）

注：入口命令默认把工件写到仓库根 `artifacts/xval_huang2007_contact_angle_inversion/`
（gitignore，本地留存）；本目录是入库副本，内容与作业输出逐字节一致。
