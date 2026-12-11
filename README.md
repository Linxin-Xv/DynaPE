# DynaPE · Dynamical Positional Encoding for Transformers

研究 Transformer 位置编码、记忆检索与长度外推的 PyTorch 实验框架。本仓库已保存首轮试验和后续长度 256 的六组实验设计。后续实验包含 141 次训练，均以三个种子运行，测试长度覆盖 64～4096。主要结果、失败案例和资源限制见 [综合报告](docs/findings.md)，各模型测试曲线见 [主对比报告](docs/round2.md)。

[复现第二轮](docs/reproduce-round2.md) · [逐次训练清单](figures/suite/verified_runs.csv) · [逐种子长程指标](figures/suite/long_range.csv) · [数学推导](docs/math.md) · [相关工作](docs/related-work.md) · [首轮报告](docs/report.md)

## 复现实验

Python 3.12。先在虚拟环境安装依赖。无 GPU 的机器可先从 PyTorch CPU 索引安装 torch，再安装 requirements.txt。执行命令时以本 Git 仓库为工作目录。

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python train.py --config configs/smoke.json --output results/reproduction
python visualize.py results/reproduction figures/reproduction
python analysis.py figures/theory-reproduction
python evaluate.py results/reproduction/fflm-rope-42 --split test --lengths 16 32 64 128
```

train.py 按任务、模型、种子依次运行，默认拒绝覆盖同名目录。中断后用原配置、原 Git 提交和相同输出目录加 --resume。每 50 步及最后一步原子保存模型、优化器和完整日志。样本流由种子、任务、划分、长度、步编号共同确定。独立流允许自然发生相同样本；无 dropout，不依赖训练过程的额外随机数。可用 manifest 中的 commit 检出相应版本来恢复已交付的运行。

模型采用 Pre-Norm、GELU、共享嵌入与输出权重、因果 SDPA、恒定学习率。相同长度的密集批次使用尾部占位，所有被评分位置均在占位之前。当前接口不接收任意 padding mask。fflm 为最终 READ 监督，fflm_lm 为交错指令/位的语言建模变体，包括中间 READ 和下一 token 损失；后者的生成概率及起止条件尚未与论文原始设置做分布对照。mqar 的零填充位置属于有效上下文。Copy/Reverse 的训练长度计入提示、输入、全部答案与末尾占位，解码评估只输入源序列和分隔符。

results/smoke 保存全部 15 个独立训练记录，results/calibration 保存仅验证集的额外收敛检查。metrics.json 中 distances 的每项是正确数和查询数。训练步时间含在线数据生成、前反向和优化器更新。测试时间含数据生成和指标计算。配置中的 formal_cpu_template 是未执行的长序列模板，batch=1 仅作内存保守起点，正式比较前须重新测量吞吐量并确定有效 batch。
