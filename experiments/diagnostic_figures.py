"""Plots of the intervention, hidden readout, learned parameter and task measurements."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from analysis import finish,write_rows


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def main():
    out=Path("figures/diagnostics")
    out.mkdir(parents=True,exist_ok=True)
    paired=read("results/round2/paired_interventions.csv")
    hidden=read("results/round2/hidden_recall.csv")
    rates=read("figures/round2/rates.csv")
    models=("nope","rope","xpos","multiscale","learnable","hybrid")
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for model in models:
        for ax,metric in zip(axes,("accuracy","both_correct")):
            selected=[r for r in paired if r["task"]=="fflm" and r["model"]==model]
            gaps=sorted({int(r["gap"]) for r in selected})
            ax.plot(gaps,[np.mean([float(r[metric]) for r in selected if int(r["gap"])==g]) for g in gaps],".-",label=model)
            ax.set(xlabel="Controlled write–read distance",ylabel=metric.replace("_"," "),ylim=(0,1))
            ax.legend(fontsize=8)
    finish(fig,out,"interventions")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for task,ax in zip(("fflm","mqar"),axes):
        for kind in ("multiscale","learnable","learnable_freq"):
            data=[r for r in rates if r["task"]==task and r["model"]==kind]
            groups=sorted({int(r["subspace"]) for r in data})
            arr=np.array([[float(r["half_life"]) for r in data if int(r["subspace"])==k] for k in groups])
            ax.plot(groups,arr.mean(1),".-",label=kind)
            ax.fill_between(groups,arr.min(1),arr.max(1),alpha=.18)
        ax.set(yscale="log",xlabel="Plane index",ylabel="Half-life in tokens",title=task.upper())
        ax.legend()
    finish(fig,out,"learned_half_lives")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for gap,ax in zip((31,127),axes):
        for model in (*models,"adaptive_spiral"):
            values=[np.mean([float(r["probe_accuracy"]) for r in hidden if r["model"]==model and int(r["layer"])==l and int(r["gap"])==gap]) for l in range(3)]
            ax.plot(range(3),values,".-",label=model)
        ax.set(xticks=[0,1,2],xlabel="Layer (0 = embedding)",ylabel="Held-out ridge readout accuracy",title=f"Distance {gap}",ylim=(0,1))
        ax.legend(fontsize=7)
    finish(fig,out,"hidden_recovery")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    budget=read("figures/round2/budget.csv")
    for task,ax in zip(("fflm","mqar"),axes):
        for model in sorted({r["model"] for r in budget}):
            data=[r for r in budget if r["task"]==task and r["model"]==model]
            ax.scatter(np.mean([float(r["train_seconds"]) for r in data]),np.mean([float(r["auc"]) for r in data]),label=model)
        ax.set(xlabel="Training wall time (seconds)",ylabel="Length-normalized accuracy AUC",title=task.upper())
        ax.legend(fontsize=6,ncols=2)
    finish(fig,out,"cost")
    symbolic=[]
    for p in sorted(Path("results/symbolic256").glob("*/metrics.json")):
        meta=json.loads((p.parent/"manifest.json").read_text())
        tests=json.loads(p.read_text())["test"]
        for t in tests:
            count=t["goal_counts"] or {}
            positives=count.get("violations",0)
            symbolic.append(dict(task=meta["task"],model=meta["kind"],seed=meta["seed"],length=t["length"],
                                 accuracy=t["accuracy"],correct=t["correct"],count=t["count"],loss=t["loss"],
                                 violations=positives,missed=count.get("missed"),false_alarms=count.get("false_alarms"),
                                 missed_rate=count["missed"]/positives if positives else None))
    if len(symbolic)!=189:
        raise ValueError("incomplete symbolic runs")
    write_rows(out/"symbolic.csv",symbolic)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for task,ax in zip(("position","state","goal"),axes):
        metric="missed_rate" if task=="goal" else "accuracy"
        for kind in ("rope","hybrid","adaptive_spiral"):
            data=[r for r in symbolic if r["task"]==task and r["model"]==kind]
            lengths=sorted({r["length"] for r in data})
            ax.plot(lengths,[np.mean([r[metric] for r in data if r["length"]==l and r[metric] is not None]) for l in lengths],".-",label=kind)
        ax.set(xscale="log",xlabel="Sequence length",ylabel=metric,title=task)
        ax.legend(fontsize=8)
    finish(fig,out,"symbolic_tasks")


if __name__=="__main__":
    main()
