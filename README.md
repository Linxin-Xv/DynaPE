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

## 第三轮训练

默认运行 [原定规模](configs/round3_full.json)。模型为 4 层、宽度 128、4 头、每头 32 维、前馈层 512、词表 256。训练长度 256，每组 5000 步，测试长度 64～4096。六种编码、三个任务和三个种子共 54 组，顺序执行。沿用原模板的 batch 1，每个长度评估 8 条序列。长序列 Copy 自回归评估耗时较长。

```bash
python train.py --output results/round3-full --threads 4
```

训练和独立评估默认使用 `--device auto`，优先选择 CUDA，不可用时自动使用 CPU。启动训练时会显示设备。请按 [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/) 安装匹配 NVIDIA 驱动的 CUDA 版 PyTorch，CPU 版无法调用 GPU。可运行 `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` 检查，最后一项应为 True。

可用 `--device cpu` 强制使用 CPU，或用 `--device cuda` 在 CUDA 不可用时直接报错。自动选择只发生在启动时，显存不足不会静默切换设备。续训支持同一环境内切换设备，manifest 会记录此前设备，数值结果可能略有差异。

可按本机调整线程数，默认 1。续训时保持线程数、配置、提交和输出目录一致，追加 `--resume`。旧的小模型检查点与完整尺寸不兼容。要调整批量或实验组合，可复制完整配置并通过 `--config` 指定，使用新的输出目录。

### 复现之前的小规模实验

```bash
python -m pytest -q
python train.py --config configs/round3_smoke.json --output results/round3-smoke
python train.py --config configs/round3_screen.json --output results/round3-screen
```

两份配置均使用种子 42，覆盖 6 种编码 × 3 个任务。smoke 每组 3 步，只检查流程。screen 每组 2000 步，训练长度上限 128，测试 64、128、256、512。每个长度评估 256 条序列，Copy 自由生成在 256 和 512 分别取前 64 和 32 条。中断后在原命令追加 `--resume`。单种子筛选只适合探索，先检查训练长度的验证表现，再用独立种子复核外推。

以 rope、multiscale、hybrid 为对照。low_protect 将低频一半平面的耗散率置零。selective_decay 为每层每头学习耗散步长 2 sigmoid(W h+b)，保持原始旋转位置。dual_clock 另学旋转步长 1+0.5 tanh(U h+c)。两种动态模型均从 multiscale 初始化，头内共享时钟，未加均值约束。缓存保留原始键和值及累计时间。动态模型长度上限 4096，超过 700 时用双精度变换与注意力。

- variable_copy 每批独立抽取源长度和间隔，分别均匀取 1～M 和 0～M，M 为 (L−2)/3 向下取整。L 包含尾部占位。自由生成只输入源、分隔符、间隔和复制指令。不同 L 会同时改变源长和间隔分布。
- controlled_mqar 使用独立键值词表，随机重排写入与查询顺序，每键查询一次。固定 pairs，增加 L 只增加中间空位。
- selective_forget 在写入后随机重写或擦除一个键，然后查询所有键。metrics.json 中 memory_counts 的 rewrite、erase、retained 各为 [正确数, 查询数]，分母为零时该项不可估计。擦除事件显式包含 NULL 值，测量最新状态读取，不能单独证明旧信息已从内部表征消失。
