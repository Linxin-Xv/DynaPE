# DynaPE · AutoDL 待训练任务

2026-12-12 从本地两条活动队列筛出 30 组尚未创建训练目录的任务。目录独立可运行，无需本地检查点。未包含 seed 42 的三组复制基线、冻结模型验证、已暂停的历史队列及任何论文文件。

| 批次 | 模型与种子 | 预算 |
|---|---|---|
| context（默认） | RoPE、MultiScale、Selective-Decay、xPos、Selective RoPE Softmax / Linear，种子 42、123、2026 | 18 组 × 3000 步，训练长度 64 |
| copy（可选） | xPos、Selective RoPE Softmax / Linear，种子 27182、31415、2026、123 | 12 组 × 10000 步，训练长度 256 |

## 任务分配

pending.json 是生成时的快照。本地队列仍会前进，GitHub 和云端无法自动看到本地新增进度。先分配机器，避免重复计费。推荐先把标记翻转留给云端，原队列进入同批次之前在本地安排暂停。复制基线按与本地相反的种子顺序排列。线性版在本地 seed 42 早期接近随机，建议检查收敛后再扩跑。

如需重新筛选，在本地 DynaPE 根目录运行以下命令。它只检查任务目录是否存在，不修改原训练。

~~~powershell
.\.venv\Scripts\python.exe autodl_pending/run.py refresh
~~~

将生成的 autodl_pending/selection.json 复制到云端同目录，随后给 list 和 run 加上 --selection selection.json。筛选不能阻止两台机器后来领取同一任务。--only 可按 pending.json 的单个任务名精确分配。

## 在 AutoDL 实例内运行

建议 Ubuntu、Python 3.12、带 CUDA 的 PyTorch 2.5.1（本地为 cu124）和 NumPy 2.x。使用已有 GitHub 读权限，勿将凭据写入 URL 或日志。以下命令只取目标目录。

~~~bash
cd /root/autodl-tmp
git clone --depth 1 --filter=blob:none --sparse --branch codex/autodl-pending https://github.com/Linxin-Xv/DynaPE.git dynape-cloud
cd dynape-cloud
git sparse-checkout set autodl_pending
cd autodl_pending
python -c "import torch,numpy; print(torch.__version__, torch.cuda.get_device_name(0))"
python run.py list --suite all
python run.py smoke
~~~

smoke 使用临时目录测试 9 种任务组合、评估及跳过已完成任务，无 GPU 时只做 CPU 测试。正式训练要求 Linux 和 CUDA。确认任务分配后，以下命令在后台启动默认 18 组。

~~~bash
nohup python -u run.py run --suite context > context.log 2>&1 &
tail -f context.log
~~~

完整交接全部剩余任务时可改用 --suite all。仅跑复制任务可用 --suite copy。单任务示例为 python -u run.py run --only copy-xpos-27182。共用一个输出目录时同一时间仅运行一个实例。每 100 步保存模型、优化器和逐步日志。中断后重复同一命令，已完成任务自动跳过，代码、PyTorch 版本和配置须一致。

## 结果与可比性

- 复制任务输出至 results/position-baselines。主测试为 clock-heldout-v1 长度 512，另有 256 至 1024 的教师强制测试及 256、512 的贪心自回归评估。
- 标记翻转任务测试 64 和 128。原三模型输出至 results/verification-v1，新增三模型输出至 results/position-baselines。报告逐样本命中数、成对全对率及首项同时正确率。
- 原始配置为 4 层、宽度 128、4 头、batch 32、FP32。不同 GPU 的浮点结果可能有差异。Selective RoPE Linear 为式 13 的稠密因果实现，未实现完整 GLA 系统。
- 结果不自动同步。下载 results 时保留相对路径，先在独立目录检查 complete.json、manifest.json 和 device.json，再合并无冲突的结果。不要用云端文件覆盖本地正在运行的任务。
