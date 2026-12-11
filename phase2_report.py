"""Generate the evidence table and current conclusion from completed jobs."""
from collections import defaultdict
from pathlib import Path
import argparse, csv, json, statistics as st


def read(d,name):
    with (d/name).open() as f:
        return list(csv.DictReader(f))


def report(d):
    info=json.loads((d/"provenance.json").read_text())
    rows=read(d,"matched_comparisons.csv")
    pairs=read(d,"paired_by_seed.csv")
    perf=read(d,"runtime_by_seed.csv")
    grouped=defaultdict(list)
    for x in rows: grouped[x["task"],x["model"]].append(x)
    lines=[
        "# DynaPE：Phase 2 低预算多种子实验",
        "",
        f"已验证 **{info['complete_runs']}/{info['expected_runs']}** 组完成。60 组静态对照及 12 组自适应消融为本轮设计；若有未完成项，不能视为完整对照。",
        "",
        f"由已发布源码基线 `{info['remote_base']}` 重建；原未上传的工作区检查点不可接入，没有把新跑的结果冒充原运行。使用 CPU / FP32、两层宽度 32、batch 4、长度 256、每组 500 步和种子 42/123/2026。模型在匹配的训练与测试样本流下比较；不等于四层、宽度 128、5,000 步的正式实验。",
        "",
        "标准 FFLM 的最近写入通常离最终查询较近，延长全序列不代表记忆跨度同比延长：请看准确率 CSV 的实际目标距离。另用配对干预检查是否跟随目标值变化、又不被无关值替换带偏。每个种子、模型、长度标准测试为 32 条序列；MQAR 每条三个查询。三种子和样本量适合筛查，不足以做强显著性或等价性主张。",
        "",
        "长程指标是长度 512、1024、2048、4096 的等权平均。Δ 是与相同种子 RoPE/xPos 的准确率差，单位百分点。配对两列以 1024 长度为准，统计编辑前后均正确的比例；这是额外受控任务，并非标准评估分布。",
        "",
        "|任务|编码|种子数|长度 256|长程均值|Δ RoPE（逐种子）|Δ xPos（逐种子）|换目标均正确|换干扰均正确|步时 ms（均值）|",
        "|---|---|---:|---:|---:|---|---|---:|---:|---:|"
    ]
    def pct(a): return f"{100 * st.mean(a):.2f}%"
    for (t,k), group in sorted(grouped.items()):
        group.sort(key=lambda x:int(x["seed"]))
        pp=[x for x in pairs if x["task"]==t and x["model"]==k and x["length"]=="1024"]
        speed=[float(x["seconds"])/int(x["updates"])*1000 for x in perf if x["task"]==t and x["model"]==k]
        def deltas(name):
            return " / ".join(f"{float(x[name])*100:+.2f}" if x[name] else "NA" for x in group)
        lines.append("|"+"|".join([t,k,str(len(group)),pct([float(x["train_length_accuracy"]) for x in group]),
            pct([float(x["long_accuracy"]) for x in group]),deltas("long_delta_vs_rope"),deltas("long_delta_vs_xpos"),
            pct([int(x["both_target_correct"])/int(x["n"]) for x in pp]),
            pct([int(x["both_noise_correct"])/int(x["n"]) for x in pp]),f"{st.mean(speed):.2f}"])+"|")
    lines += ["","逐长度、逐种子和原始计数见本目录 CSV/JSONL。不同模型运行阶段的并行负载可能不同，步时是本机实测，不作为硬件级速度排名。"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("artifacts",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(report(a.artifacts))
