"""Summarize only completed runs; never impute missing cells."""
import sys,json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from analysis import finish,write_rows

def summarize(root,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted(root.glob("*/metrics.json")):
        cfg=json.loads((path.parent/"manifest.json").read_text())
        metrics=json.loads(path.read_text())
        log=json.loads((path.parent/"train.json").read_text())
        for test in metrics["test"]:
            rows.append({k:cfg[k] for k in ("task","kind","seed","parameters","pe_parameters")} |
                        {k:test[k] for k in ("length","loss","accuracy","exact","free_accuracy","free_exact","seconds")} |
                        dict(val_loss=metrics["validation"]["loss"],updates=len(log),
                             first10_loss=np.mean([r["loss"] for r in log[:10]]),
                             last10_loss=np.mean([r["loss"] for r in log[-10:]]),
                             train_tokens=sum(r["tokens"] for r in log),
                             train_s=sum(r["seconds"] for r in log)))
    write_rows(out/"summary.csv",rows)
    for task in sorted({r["task"] for r in rows}):
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for path in sorted(root.glob(f"{task}-*/metrics.json")):
            cfg=json.loads((path.parent/"manifest.json").read_text())
            label=f'{cfg["kind"]} ({cfg["seed"]})'
            log=json.loads((path.parent/"train.json").read_text())
            axes[0].plot([r["update"] for r in log],[r["loss"] for r in log],label=label)
            tests=json.loads(path.read_text())["test"]
            axes[1].plot([t["length"] for t in tests],[t["accuracy"] for t in tests],".-",label=label)
            dist=tests[-1]["distances"]
            gaps=sorted(map(int,dist))
            axes[2].plot(gaps,[dist[str(g)][0]/dist[str(g)][1] for g in gaps],".",label=label)
        for ax,x,y in zip(axes,["Update","Test length","Distance at longest length"],["Training loss","Token accuracy","Token accuracy"]):
            ax.set(xlabel=x,ylabel=y)
        axes[0].legend(fontsize=7)
        fig.suptitle("Measured • "+task)
        finish(fig,out,task)

if __name__=="__main__":
    summarize(Path(sys.argv[1]),Path(sys.argv[2]))
