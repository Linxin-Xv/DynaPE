"""Summaries over independent training seeds, paired differences and raw curves."""
import csv
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from analysis import finish,write_rows


def interval(values):
    if len(values)!=3:
        raise ValueError("three seeds required")
    mean=np.mean(values)
    sd=np.std(values,ddof=1)
    margin=4.30265273*sd/math.sqrt(3)
    return dict(mean=mean,sd=sd,ci_low=mean-margin,ci_high=mean+margin)


def effective(lengths,acc,t):
    last=None
    for length,value in zip(lengths,acc):
        if value<t:
            break
        last=length
    return last


def summarize():
    root=Path("results/round2")
    out=Path("figures/round2")
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(Path("configs/round2.json").read_text())
    raw=[]
    budget=[]
    learned=[]
    for task in cfg["tasks"]:
        for model in cfg["models"]:
            for seed in cfg["seeds"]:
                path=root/f"{task}-{model}-{seed}"
                log=json.loads((path/"train.json").read_text())
                meta=json.loads((path/"manifest.json").read_text())
                m=json.loads((path/"metrics.json").read_text())
                tests=m["test"]
                lengths=[t["length"] for t in tests]
                acc=[t["accuracy"] for t in tests]
                assert lengths==cfg["eval_lengths"] and len(log)==cfg["steps"]
                assert all(math.isfinite(t["loss"]) for t in tests)
                tag=dict(task=task,model=model,seed=seed)
                for t in tests:
                    raw.append(tag|{k:t[k] for k in ["length","correct","count","accuracy","exact","loss","seconds"]})
                sec=sum(step["seconds"] for step in log)
                tokens=sum(step["tokens"] for step in log)
                b=tag|dict(train_seconds=sec,train_tokens=tokens,tokens_per_second=tokens/sec,
                           val_loss=m["validation"]["loss"],parameters=meta["parameters"],
                           peak_grad=max(step["gradient_norm"] for step in log),
                           auc=np.trapezoid(acc,lengths)/(lengths[-1]-lengths[0]))
                for threshold in (90,95):
                    le=effective(lengths,acc,threshold/100)
                    b[f"L_eff_{threshold}"]=le
                    b[f"E_{threshold}"]=le/cfg["length"] if le else None
                budget.append(b)
                if model in ("learnable","learnable_freq","hybrid","multiscale"):
                    for l,layer in enumerate(m["alpha"]):
                        for h,head in enumerate(layer):
                            for i,a in enumerate(head):
                                learned.append(tag|dict(layer=l,head_or_shared=h,subspace=i,alpha=a,
                                                         half_life=math.log(2)/a if a else "infinity"))
    write_rows(out/"test.csv",raw)
    write_rows(out/"budget.csv",budget)
    write_rows(out/"rates.csv",learned)
    stats=[]
    for task in cfg["tasks"]:
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for j,model in enumerate(cfg["models"]):
            means=[]
            for length in cfg["eval_lengths"]:
                def values(kind):
                    return [r["accuracy"] for r in raw if r["task"]==task and r["model"]==kind and r["length"]==length]
                a=values(model)
                base=values("rope")
                group=interval(a)
                stats.append(dict(task=task,model=model,length=length)|group|
                             {"paired_vs_rope_"+k:v for k,v in interval(np.subtract(a,base)).items()})
                means.append(group["mean"])
            ax=axes[int(j>=5)]
            ax.plot(cfg["eval_lengths"],means,marker=".",label=model)
        for ax in axes:
            ax.set(xscale="log",ylim=(0,1),xlabel="Sequence length",ylabel="Mean query accuracy")
            ax.set_xticks(cfg["eval_lengths"],labels=cfg["eval_lengths"],rotation=35)
            ax.legend()
        fig.suptitle(f"{task.upper()} • three seeds • trained at length 256")
        finish(fig,out,task)
    write_rows(out/"seed_statistics.csv",stats)


if __name__=="__main__":
    summarize()
