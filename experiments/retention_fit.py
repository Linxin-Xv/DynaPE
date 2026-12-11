"""Leave-one-distance-out validation of descriptive retention curves."""
import csv
import itertools
from pathlib import Path
import numpy as np
from analysis import write_rows


def designs(d):
    yield "constant",[],np.ones((len(d),1))
    for h in (2,8,32,128,512):
        yield "exponential",[h],np.column_stack([np.ones(len(d)),2**(-d/h)])
        for beta in (.25,.5,1.,2.):
            yield "power",[h,beta],np.column_stack([np.ones(len(d)),(1+d/h)**(-beta)])
    for a,b in itertools.combinations([2,8,32,128,512],2):
        yield "multiscale",[a,b],np.column_stack([np.ones(len(d)),2**(-d/a),2**(-d/b)])


def main():
    path=Path("results/round2")
    with (path/"paired_interventions.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["task"]=="fflm"]
    out=[]
    for model,seed in sorted({(r["model"],r["seed"]) for r in rows}):
        group=sorted((r for r in rows if r["model"]==model and r["seed"]==seed),key=lambda r:int(r["gap"]))
        d=np.array([int(r["gap"]) for r in group],float)
        y=np.array([float(r["accuracy"]) for r in group])
        for i in range(len(d)):
            train=np.arange(len(d))!=i
            best={}
            for family,params,X in designs(d):
                w=np.linalg.lstsq(X[train],y[train],rcond=None)[0]
                p=X@w
                if not np.all((p>=0)&(p<=1)):
                    continue
                err=np.mean((p[train]-y[train])**2)
                if family not in best or err<best[family][0]:
                    best[family]=(err,p[i],params)
            for family,(err,p,params) in best.items():
                out.append(dict(model=model,seed=seed,held_out_gap=int(d[i]),family=family,
                                shape_parameters=str(params),train_mse=err,predicted=p,
                                observed=y[i],validation_squared_error=(p-y[i])**2))
    write_rows(path/"retention_validation.csv",out)


if __name__=="__main__":
    main()
