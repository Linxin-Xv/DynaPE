# 首轮文献记录

核对范围为下列论文摘要、ACL 条目、TorchScale 的 xPos 实现、Zoology 数据生成器说明和 MAD 仓库说明。许可证据来自 GitHub 仓库元数据。表中 arXiv 链接指向预印本记录。尚未逐篇核实最终发表版本、第三方依赖授权和上游代码版本历史。

|来源|对实验设计的影响|参考实现及仓库许可证|
|---|---|---|
|[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)|同频率的 Q/K 旋转产生相对相位，是零耗散基准。|[RoFormer](https://github.com/ZhuiyiTechnology/roformer)，Apache-2.0|
|[A Length-Extrapolatable Transformer，ACL 2023](https://aclanthology.org/2023.acl-long.816/)|显式互逆缩放已有先例。独立实现使用 TorchScale 默认 scale_base=512。|[xPos 源码](https://github.com/microsoft/torchscale/blob/main/torchscale/component/xpos_relative_position.py)，MIT|
|[The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466)|保留 NoPE 作为可学习顺序模式的强对照。Copy 的数据格式在本仓库独立定义。|[长度泛化实验](https://github.com/McGill-NLP/length-generalization)，MIT|
|[Exposing Attention Glitches with Flip-Flop Language Modeling](https://arxiv.org/abs/2306.00946)|WRITE/READ/IGNORE 测量指定状态读取。多次读的轨迹可引入中间答案，另设末次读取版本。|上游代码未核实|
|[Lost in the Middle](https://arxiv.org/abs/2307.03172)|提示检索结果应按目标位置分层。单维距离曲线不能识别独立的位置效应。|代码未核实|
|[Zoology](https://github.com/HazyResearch/zoology/blob/main/zoology/data/multiquery_ar.py)|前缀键值对、无放回采样、后缀偶数槽查询、幂律权重、只监督查询。首轮采用零填充干扰和 64 词表，修改了默认数据分布。|Apache-2.0|
|[MAD-Lab](https://github.com/athms/mad-lab)|以机制明确的合成任务检验架构假设。|MIT|
|[RULER](https://arxiv.org/abs/2404.06654)|上下文窗口、检索距离和任务复杂度需分别控制。|[RULER](https://github.com/NVIDIA/RULER)，Apache-2.0|
|[Mamba](https://arxiv.org/abs/2312.00752)|内容选择性状态演化为自适应时间实验提供参照。|[Mamba](https://github.com/state-spaces/mamba)，Apache-2.0|
|[Forgetting Transformer](https://arxiv.org/abs/2503.02130)|对未归一化注意力权重施加门控与缩放有符号点积在数学上不同，负 logit 趋近零可能提高对应权重。|[FoX](https://github.com/zhixuan-lin/forgetting-transformer)，MIT|

固定多尺度模型与 xPos 共享“每个二维平面一个正缩放与一个旋转”的核族。两者在此处的差异是衰减率随通道变化的安排。潜在研究价值在于配对数据下的半衰距离、可辨识性及误差曲线能否形成跨任务、跨种子的可重复联系。LieRE、GRAPE、CARoPE 的优先权、发表记录、公式及实现仍待逐篇复核；本阶段无原创性结论。

## 多种子实验补记

核对了 arXiv 作者摘要及版本编号。LieRE 在更一般的生成元空间学习稠密反对称矩阵，适用于多维位置；本仓库的非正规对照取固定二维 Ω−D，谱与范数分析包含耗散。GRAPE 给出了基于群作用的统一描述，涵盖乘法旋转与加性 logit 偏置。这里的半衰距离安排和时间步门控属于检验对象，旋转群及指数表示已有先例。CARoPE 的确切文献标识本轮尚未核实。这两条补记的代码授权和正式发表状态也尚未核实。[LieRE: Lie Rotational Positional Encodings](https://arxiv.org/abs/2406.10322v5) · [Group Representational Position Encoding](https://arxiv.org/abs/2512.07805v6)
