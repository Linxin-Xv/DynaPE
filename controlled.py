"""Single-write FFLM stress test. Fixed final read confounds position with distance."""
import argparse
import csv
import json
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from analysis import write_rows, finish
from benchmarks import stream
from model import Decoder


@torch.inference_mode()
def sweep(root,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted(root.glob("fflm-*/manifest.json")):
        m=json.loads(path.read_text())
        net=Decoder(m["config"],m["kind"])
        net.load_state_dict(torch.load(path.parent/"checkpoint.pt")["model"])
        net.eval()
        ratios=[.05,.10,.25,.50,.75,.90,.95]
        lengths=[16,32,64,128]
        grid=[]
        for L in lengths:
            line=[]
            for ratio in ratios:
                n=L//2
                slot=round(ratio*(n-2))
                # Reuse identical bit sequences across target placements and models.
                g=stream(m["seed"],"single-write-stress","fflm",L,0)
                bits=torch.randint(2,(128,n),generator=g)
                x=torch.empty(128,L-1,dtype=torch.long)
                x[:,::2]=3
                x[:,1::2]=bits[:,:-1]
                x[:,2*slot]=2
                x[:,-1]=4
                correct=(net(x)[:,-1].argmax(-1)==bits[:,slot]).sum().item()
                line.append(correct/128)
                rows.append(dict(kind=m["kind"],seed=m["seed"],length=L,ratio=ratio,
                                 write_bit=2*slot+1,query=L-2,distance=L-3-2*slot,
                                 correct=correct,total=128))
            grid.append(line)
        fig,ax=plt.subplots()
        im=ax.imshow(grid,aspect="auto",vmin=0,vmax=1)
        ax.set(xticks=range(len(ratios)),xticklabels=ratios,yticks=range(len(lengths)),
               yticklabels=lengths,xlabel="Fraction of eligible write slots",ylabel="Full token budget",
               title="Measured single-write accuracy • "+m["kind"])
        fig.colorbar(im,ax=ax)
        finish(fig,out,path.parent.name)
    write_rows(out/"counts.csv",rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    sweep(args.root,args.out)
