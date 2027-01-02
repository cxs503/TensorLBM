# T16 GEMM fast-path path selection contract audit

## 具体任务
审计 `tensorlbm.gemm_step` 中 split/packed 路径选择逻辑，验证其对非法 grid/tau/dtype 组合的容错性，并交付 fail-closed 校验器与测试。

## 为什么值得做
SITE_ADAPT 主题要求“生产配置合同”必须 fail-closed。当前 gemm_step.py 的路径选择逻辑缺乏显式输入校验，非法参数可能静默降级或产生非有限输出，违反工程成熟化专项的“输入合同”要求。

## 查了哪些来源确认不重复
- 已扫描 `/root/tp-agent/themes/CLAIMS.jsonl` 中 SITE_ADAPT 主题 T01-T15 全部登记行，T16 未被认领。
- 已检查仓内 `tests/test_gemm_step.py` 与 `src/tensorlbm/gemm_step.py`，路径选择逻辑无独立 fail-closed 审计。

## 验收
- 对 gemm_step.py 路径选择逻辑复现 >=10 类非法 grid/tau/dtype 组合被接受或静默降级
- 新增校验器后 15/15 预声明突变 fail-closed 且 0 崩溃
- 合法 FP64/FP32 小格前向逐位一致
- 新增 pytest>=12 通过
- 一键 JSON/MD 证据
- 全部新增文件 site_gate=[]

## 预算
容器内 pytest 运行，墙钟 <5 min，无远端机时。
