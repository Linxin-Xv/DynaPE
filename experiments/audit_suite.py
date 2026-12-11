"""Verify every registered run and summarize metric uncertainty over seeds."""
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from analysis import write_rows,finish
from matplotlib import pyplot as plt
from experiments.round2_summary import interval

DESIGNS=("round2","adaptive256","copy256","symbolic256","matrix256","duration256")


def read(path):
    return json.loads(path.read_text())


def main():
    out=Path("figures/suite")
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    curves=[]
    summary=defaultdict(list)
    for design in DESIGNS:
        c=read(Path(f"configs/{design}.json"))
        expected={f"{t}-{m}-{s}" for t in c["tasks"] for m in c["models"] for s in c["seeds"]}
        root=Path("results")/design
        assert {p.parent.name for p in root.glob("*/metrics.json")}==expected
        for name in sorted(expected):
            path=root/name
            meta=read(path/"manifest.json")
            cfg_blob=subprocess.check_output(["git","show",f'{meta["commit"]}:configs/{design}.json'])
            assert json.loads(cfg_blob)==meta["config"]==c
            log=read(path/"train.json")
            ck=torch.load(path/"checkpoint.pt",map_location="cpu")
            assert json.loads(json.dumps(ck["logs"]))==log and len(log)==c["steps"], name
            assert all(torch.isfinite(v).all() for v in ck["model"].values())
            tokens=sum(r["tokens"] for r in log)
            assert tokens==c["length"]*c["batch"]*c["steps"]
            assert all(math.isfinite(r["loss"]) and math.isfinite(r["gradient_norm"]) for r in log)
            m=read(path/"metrics.json")
            assert [r["length"] for r in m["test"]]==c["eval_lengths"]
            for t in m["test"]:
                assert math.isfinite(t["loss"]) and t["accuracy"]==t["correct"]/t["count"]
                group=(design,meta["task"],meta["kind"],t["length"])
                summary[group].append(t["accuracy"])
            records.append(dict(study=design,task=meta["task"],model=meta["kind"],seed=meta["seed"],
                                code=meta["commit"],updates=len(log),tokens=tokens,validation_loss=m["validation"]["loss"],
                                parameters=meta["parameters"],pe_parameters=meta["pe_parameters"],
                                train_seconds=sum(r["seconds"] for r in log),test_seconds=sum(t["seconds"] for t in m["test"])))
            if design=="duration256":
                for r in log:
                    if "validation" in r:
                        curves.append(dict(model=meta["kind"],seed=meta["seed"],step=r["update"],
                                           accuracy=r["validation"]["accuracy"],loss=r["validation"]["loss"]))
    write_rows(out/"verified_runs.csv",records)
    write_rows(out/"validation_duration.csv",curves)
    write_rows(out/"accuracy_by_seed_group.csv",[dict(study=s,task=t,model=m,length=L)|interval(a)
                                                 for (s,t,m,L),a in summary.items()])
    fig,ax=plt.subplots()
    for model in ("rope","multiscale"):
        data=[r for r in curves if r["model"]==model]
        steps=sorted({r["step"] for r in data})
        ax.plot(steps,[np.mean([r["accuracy"] for r in data if r["step"]==step]) for step in steps],".-",label=model)
    ax.axhline(1/3,color="gray",ls="--",label="Uniform among three written values")
    ax.set(xlabel="Optimizer updates",ylabel="Validation query accuracy",ylim=(0,1))
    ax.legend()
    finish(fig,out,"duration")


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
