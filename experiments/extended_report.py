"""Build a report from complete checkpoints, preserving every model and seed."""
import csv
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from analysis import finish,write_rows
from experiments.round2_summary import interval,effective


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def records():
    for design in ("round2","adaptive256","copy256"):
        cfg=json.loads(Path(f"configs/{design}.json").read_text())
        for task in cfg["tasks"]:
            for kind in cfg["models"]:
                for seed in cfg["seeds"]:
                    folder=Path(f"results/{design}/{task}-{kind}-{seed}")
                    m=json.loads((folder/"metrics.json").read_text())
                    meta=json.loads((folder/"manifest.json").read_text())
                    log=json.loads((folder/"train.json").read_text())
                    assert len(log)==cfg["steps"] and [t["length"] for t in m["test"]]==cfg["eval_lengths"]
                    sec=sum(r["seconds"] for r in log)
                    for t in m["test"]:
                        yield dict(design=design,task=task,model=kind,seed=seed,train_s=sec,
                                   tokens_per_second=sum(r["tokens"] for r in log)/sec,
                                   val_loss=m["validation"]["loss"],parameters=meta["parameters"],
                                   extra_parameters=meta["parameters"]-19200,
                                   test_s=t["seconds"],length=t["length"],accuracy=t["accuracy"],
                                   exact=t["exact"],loss=t["loss"],correct=t["correct"],count=t["count"],
                                   free_samples=t.get("free_samples",0),free_accuracy=t["free_accuracy"],
                                   free_exact=t["free_exact"])


def main():
    out=Path("figures/extended")
    out.mkdir(parents=True,exist_ok=True)
    raw=list(records())
    write_rows(out/"all_runs.csv",raw)
    grouped=[]
    effective_rows=[]
    report=["# 三种子长度外推实验","",
        "CPU FP32，训练长度 256，评估覆盖 64、128、256、512、1024、2048、4096。每个模型、任务以种子 42、123、2026 从头训练 500 步，batch 4，每次处理 512,000 个 token。主体为两层、宽度 32、2 头、MLP 64，词表 64。FFLM 和 MQAR 对比 10 种静态方案及两种自适应时间方案，Copy 对比 10 种静态方案。共 102 次训练。所有配置共享配对数据；本轮使用独立于上一轮的划分前缀。","",
        "每个种子每个长度评估 16 条序列。FFLM 每条一个最终读取，MQAR 每条三个查询。Copy 的教师强制评分覆盖全部 16 条，自由生成在长度 64～256 评估 16 条，在 512～4096 评估预定的头两条，以限制长序列逐 token 解码成本。长长度下的自由生成整序列准确率因此只能作为低样本量诊断。","",
        "五步计时包括生成训练数据、前反向及 AdamW 更新。长度 256、batch 4 的四层宽度 128 模型为 0.123 秒/步，两层宽度 32 为 0.012 秒/步；长度 4096、batch 1 的完整多尺度前向分别为 0.666 和 0.089 秒。原始规模测时同样使用 64 词表。并行运行时共享 CPU，日志中的墙钟耗时包含竞争。","",
        "## 测试准确率","",
        "表中为各独立种子查询或 token 准确率的均值（%）。Copy 的最后一列单列自由生成 token 准确率。逐种子分子、分母、损失、耗时见 [完整 CSV](../figures/extended/all_runs.csv)。","",
        "|任务|模型|64|256|1024|4096|4096 自由生成|","|---|---|---:|---:|---:|---:|---:|"]
    for task in ("fflm","mqar","copy"):
        kinds=list(dict.fromkeys(r["model"] for r in raw if r["task"]==task))
        fig,axs=plt.subplots(1,2,figsize=(13,5))
        for j,kind in enumerate(kinds):
            sample=[r for r in raw if r["task"]==task and r["model"]==kind]
            lengths=sorted({r["length"] for r in sample})
            curve=[]
            for L in lengths:
                data=[r for r in sample if r["length"]==L]
                a=[r["accuracy"] for r in data]
                ref={r["seed"]:r["accuracy"] for r in raw if r["task"]==task and r["model"]=="rope" and r["length"]==L}
                diff=[r["accuracy"]-ref[r["seed"]] for r in data]
                grouped.append(dict(task=task,model=kind,length=L)|interval(a)|
                               {"paired_"+k:v for k,v in interval(diff).items()})
                curve.append(np.mean(a))
            lastfree=np.mean([r["free_accuracy"] for r in sample if r["length"]==4096]) if task=="copy" else None
            text="|".join(f"{100*curve[i]:.1f}" for i in (0,2,4,6))
            free=f"{100*lastfree:.1f}" if lastfree is not None else "—"
            report.append(f"|{task}|{kind}|{text}|{free}|")
            axs[j//6].plot(lengths,curve,marker=".",label=kind)
            for seed in (42,123,2026):
                a=[r["accuracy"] for r in sample if r["seed"]==seed]
                row=dict(task=task,model=kind,seed=seed,auc=np.trapezoid(a,lengths)/(lengths[-1]-lengths[0]))
                for threshold in (90,95):
                    le=effective(lengths,a,threshold/100)
                    row[f"L_eff_{threshold}"]=le
                    row[f"E_{threshold}"]=le/256 if le else None
                effective_rows.append(row)
        for ax in axs:
            ax.set(xscale="log",ylim=(0,1),xlabel="Context length",ylabel="Mean accuracy")
            ax.legend(fontsize=8)
        fig.suptitle(f"{task.upper()} • length 256 training • three seeds")
        finish(fig,out,task)
    write_rows(out/"statistics.csv",grouped)
    write_rows(out/"effective_lengths.csv",effective_rows)
    report+=["","区间采用三个种子均值的双侧 95% Student t 区间（自由度 2），同时保存同种子相对 RoPE 的配对差值区间。种子同时决定初始化和生成数据，区间包含两类变化，样本少且未做多重比较校正。空的有效长度表示最短测试长度已低于阈值。归一化 AUC 对线性长度轴作梯形积分。详见 [统计量](../figures/extended/statistics.csv) 和 [逐种子有效长度](../figures/extended/effective_lengths.csv)。"]
    Path("docs/round2.md").write_text("\n".join(report)+"\n")


if __name__=="__main__":
    main()
