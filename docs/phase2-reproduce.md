# Phase 2 复现与来源

## 一键复现

在这个分支的检出目录中，用 Python 3.12 安装 README 所列依赖。本次使用 CPU 版 PyTorch 2.15.0+cpu、FP32。每个种子独立运行；同一个输出目录中，每个任务、编码、种子组合有自己的检查点。

```bash
python -m pytest -q
for seed in 42 123 2026; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python phase2_run.py --seed "$seed" --output results-local/phase2
done
python phase2_summarize.py results-local/phase2 results-local/phase2-summary \
  --source . --remote-base d650f9c996fd51ca13e3fb75669418fe21bb4812
python phase2_report.py results-local/phase2-summary --out results-local/phase2-summary/report.md
```

为节省墙钟时间，实际三个种子并行，每个训练进程固定一个 PyTorch 线程。同一工作区中断后，使用相同代码提交、环境、配置和输出目录重跑。换环境时不要假定旧检查点可以直接续跑，先检查 manifest。

## 来源与数值变更

这批训练从 GitHub 已发布的源码重建，未使用原 Codex 任务未上传的检查点。结果记录里的提交是执行环境中的 Git 身份，与 GitHub 发布提交的身份不同；用 `provenance.json` 的文件哈希和 `remote_base` 对照。18 组不涉及长序列分块的早期结果未重算；另有 3 组 Multiscale 的 500 步检查点在修改长序列评估内核后重载，只补评估。其 `metrics.evaluation_revision` 和原 manifest 分别记录评估和训练出处，长度 256 的训练路径未改变。

长序列、依距离衰减的注意力使用因果分块：将每个查询块的时间中心设为其最后一个 token，并剔除对全块都在未来的键。对剩余键计算共同中心下的互逆缩放，因而键的指数非正，查询的正指数受块内跨度约束；真正的相对位置核不变。长度 1472、单样本、同权重 FP32 的静态和自适应 Multiscale 对原显式核的全序列 logits 最大绝对差均小于 2.1e-7；26 项测试通过。这个对照验证内核而非新编码的任务优势，合成任务结果也不能外推到自然语言。

自适应时间的每层增量为 1 + 0.25 tanh(w·h + b)，只依赖当前因果隐藏状态；w、b 零初始化，以单位步长起步。不使用全序列归一化，以免引入未来信息；这里未实现额外的全局尺度正则。比较 Adaptive-RoPE 对 RoPE，以及 Adaptive-Multiscale 对 Multiscale。两种自适应版在同一模型规模下各增加 66 个可训练参数。
