# X160: SUBOFF FMM 壁面距离场收敛性验证

## 具体任务
对平板几何（flat plate）验证 `tensorlbm.boundary.wall_model.compute_wall_distance_fmm` 的壁面距离场计算精度，与解析解比较。

## 为什么值得做
- FMM 壁面距离场是 wall-model LES 和 BFL 墙模型的基础输入
- 如果距离场有系统误差，会影响整个 wall-model 的剪切应力计算
- 平板几何有解析解，可以精确验证
- 这是 SUBOFF 精度链中最底层的几何验证

## 查了哪些来源确认不重复
- 检查了 `tools/suboff_accuracy/` 下所有 X* 文件，最高到 X159
- X104 做 C_T(Re) ladder，X105 做 factorial interaction
- X150-X159 系列主要做审计和修复验证
- 没有专门的 FMM 壁面距离场精度验证

## 验收标准
- 平板几何（nz=ny=nx=30）下，FMM 距离场与解析解的最大绝对误差 < 1 lattice unit
- 收敛性：网格细化时误差单调下降

## 预算
- 容器内微型冒烟：30^3 网格，200 步 FMM
- 无远端算力需求
