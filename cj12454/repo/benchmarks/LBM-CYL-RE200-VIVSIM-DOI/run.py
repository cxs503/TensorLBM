#!/usr/bin/env python3
"""LBM-CYL-RE200-VIVSIM-DOI (R1) — 一键复现入口。

2D 自由来流圆柱 Re=200 涡街，对标 haimingz/vivsim @ fb84b12 源码内嵌的
DOI 参考值（CD_REF=1.389 / CL_REF=0.718，三篇 DOI 平均，出处见 case.json）。

本入口**不另起炉灶**：直接复用仓内已移植的 vivsim 口径对标链
``benchmarks/cross_validation/vivsim_cylinder_re200/xval_vivsim_cylinder_re200.py``
（D2Q9 MRT + far-field BC + 下游 sponge + 固体冻结/半步反弹 + Ladd MEM 测力，
该链在 benchmarks/verified/cylinder/re200 上验证过 Cd 误差 0.65%/-0.92%）。
口径与 OSS 逐行对齐：cd_mean = mean(cd[TM//2:])、cl_peak = max(|cl[TM//2:]|)
（flow_pass_cylinder.py:197-198）。

用法（仓根目录）::

    PYTHONPATH=src python3 benchmarks/LBM-CYL-RE200-VIVSIM-DOI/run.py \
        --D 16 --u 0.1 --out runs/vivsim_re200.json --series runs/vivsim_re200.npz

其余参数（--re/--conv-lengths/--steps/--sponge-d/--alpha/--st-seed/--threads/
--dtype/--strict）透传给复用链，默认值即本案例规格（30D×20D 域、圆心 10D、
150 D/U0 = 24000 步）。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(HERE.parent / "cross_validation" / "vivsim_cylinder_re200"))

import xval_vivsim_cylinder_re200 as xval  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(xval.main())
