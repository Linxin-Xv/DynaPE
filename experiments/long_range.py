"""Equally weighted OOD accuracy per training seed with matched controls."""
import json
from pathlib import Path
from statistics import mean
from analysis import write_rows
from experiments.audit_suite import DESIGNS


def main():
    rows=[]
    for design in DESIGNS:
        for path in sorted(Path("results",design).glob("*/metrics.json")):
            meta=json.loads((path.parent/"manifest.json").read_text())
            tests={r["length"]:r for r in json.loads(path.read_text())["test"]}
            row=dict(study=design,task=meta["task"],model=meta["kind"],seed=meta["seed"],
                     parameters=meta["parameters"],accuracy_256=tests[256]["accuracy"])
            row["ood_mean"]=mean(tests[L]["accuracy"] for L in (512,1024,2048,4096))
            rows.append(row)
    for r in rows:
        group="round2" if r["study"] in ("adaptive256","matrix256") else r["study"]
        def difference(control):
            ref=next(x for x in rows if x["study"]==group and x["model"]==control and
                     x["task"]==r["task"] and x["seed"]==r["seed"])
            return r["ood_mean"]-ref["ood_mean"]
        r["difference_vs_rope"]=difference("rope")
        r["difference_vs_matched_static"]=None
        if group=="round2" and r["model"] in ("adaptive_time","adaptive_spiral","matrix_block"):
            control="rope" if r["model"]=="adaptive_time" else "multiscale"
            r["difference_vs_matched_static"]=difference(control)
    write_rows(Path("figures/suite/long_range.csv"),rows)


if __name__=="__main__":
    main()
