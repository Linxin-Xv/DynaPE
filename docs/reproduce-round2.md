# 复现长度 256 实验

各次运行的 manifest 保存源码提交。要数值复现，请检出对应提交，按 README 安装 CPU 依赖，在仓库根目录执行。已归档的结果目录须保留，新的实验可在新克隆中把 results 下对应的已跟踪实验目录移至备份位置，再运行。每个种子分片会自动遍历配置中全部任务与模型。

```bash
python -m pytest -q
for design in round2 adaptive256 copy256 symbolic256 matrix256 duration256; do
  for seed in 42 123 2026; do
    python -m experiments.round2 --config "$design" --seed "$seed"
  done
done
python -m experiments.audit_suite
python -m experiments.long_range
python -m experiments.copy_distance
python -m experiments.time_and_frequency
python -m experiments.round2_summary
python -m experiments.extended_report
python -m experiments.paired_recall
python -m experiments.retention_fit
python -m experiments.hidden_recall
python -m experiments.diagnostic_figures
python -m experiments.matrix_spectrum
```

round2 原始运行提交的分片脚本只接受 --seed；在该提交直接运行 python -m experiments.round2 --seed 42，并对另外两个种子重复。最终提交接受上述全部设计。--resume 从原提交的原子检查点继续。每个设计均固定任务、评估长度和模型列表。中断后的训练样本由更新步编号恢复。

## 测量口径

- FFLM 的自然生成过程随着长度增加也增加写入次数，最近一次写入距离往往仍短。额外配对实验在长度 256 固定读位置，改变最后有效 WRITE 的距离，并记录干扰等价变换和翻转目标的结果。
- MQAR 保持三对不同键和值。改变绑定实验循环重排三个值，使每个查询答案均改变；等价变换重排完整键值对。JS 使用全部词表分布、自然对数。三对全部给出的候选值均匀猜中单个查询的期望为 1/3。
- 位置检索以四种已知标记指出四个候选值，在最后一个位置按标记查询；该设置测试标记辅助检索。状态追踪使用四次仿射模 17 转移。约束判定从序列开头读取阈值与初始整数，进行四次随机加减后判断最后一步是否达到或超出阈值。报告错过真实违规的比例，并保存正例数、漏报与误报数。该判定是符号分类任务。
- 每层读取探针在固定距离的 256 条样本上拟合带截距、固定岭惩罚 1 的二元线性回归，另以 128 条样本阈值化评分。层 0 是 READ 的输入嵌入。有效秩采用中心化表示的平方奇异值分布的熵指数，常量表示记为零。注意力统计取最终 READ 对来源位的权重、相对最近 IGNORE 位的 logit 差，以及头内熵。
- 保持率拟合按六个受控距离留一验证，使用训练距离平方误差选择形状网格，输出恒定、指数、幂律和双尺度模型的验证误差。共享原始轨迹会使距离间观测相关。拟合仅作描述；外插到其他任务或距离需独立数据。
- Copy 的补充干预使用独立流，每个种子、长度和模型各 64 条。固定模型仅看到首个输出之前的前缀。原始、修改第一个源符号、修改查询左侧 127 token 处符号共用同一前缀的其余部分；替换值在 56 个数据符号上循环加一。长度 256 时两个编辑重合，作为实现校验。
