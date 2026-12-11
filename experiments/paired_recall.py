"""Post-training interventions on held-out inputs. Run from the repository root."""
import json
from pathlib import Path
import torch
from analysis import write_rows
from benchmarks import batch
from model import Decoder


def js(p,q):
    lp,lq=p.log_softmax(-1),q.log_softmax(-1)
    mid=torch.logaddexp(lp,lq)-torch.log(torch.tensor(2.))
    return ((lp.exp()*(lp-mid)).sum(-1)+(lq.exp()*(lq-mid)).sum(-1))/2


def probes(task,seed,gap,index):
    L,B=256,8
    x,y,d=batch(task,L,B,seed,"round2-heldout-intervention",index)
    if task=="fflm":
        target=L-2-gap
        # Start from the same history and noise for every gap.
        x[:,target-1]=2
        x[:,target+1:L-2:2]=3
        q=torch.full((B,1),L-2)
        answer=x[:,target:target+1]
        # Hidden future READ result is removed from all sequences.
        x=x[:,:-1]
        flip=x.clone()
        flip[:,target]=1-answer[:,0]
        noise=x.clone()
        bits=noise[:,1::2]
        bits.copy_(torch.where(noise[:,:-1:2]==3,1-bits,bits))
        return x,flip,noise,q,answer,1-answer
    q=(y>=0).nonzero()[:,1].reshape(B,-1)
    answer=y.gather(1,q)
    flip=x.clone()
    values=x[:,1:6:2]
    permuted=values.roll(1,1)
    flip[:,1:6:2]=permuted
    alternative=permuted.gather(1,(answer[:,:,None]==values[:,None]).long().argmax(-1))
    noise=x.clone()
    # Keep keys and their bindings but reverse the order of the three prefix pairs.
    noise[:,:6]=x[:,:6].reshape(B,3,2).flip([1]).reshape(B,6)
    return x,flip,noise,q,answer,alternative


@torch.inference_mode()
def measure(path):
    meta=json.loads((path/"manifest.json").read_text())
    net=Decoder(meta["config"],meta["kind"])
    net.load_state_dict(torch.load(path/"checkpoint.pt")["model"])
    net.eval()
    rows=[]
    for gap in ([1,7,31,63,127,251] if meta["task"]=="fflm" else [None]):
        buckets=[]
        for i in range(16):
            x,flip,noise,q,answer,alt=probes(meta["task"],meta["seed"],gap,i)
            def logits(tokens):
                return net(tokens)[torch.arange(x.size(0))[:,None],q]
            base,changed,equiv=map(logits,(x,flip,noise))
            pred=base.argmax(-1)
            eq_pred=equiv.argmax(-1)
            buckets.append(torch.stack([
                pred==answer,changed.argmax(-1)==alt,(pred==answer)&(changed.argmax(-1)==alt),
                eq_pred==answer,eq_pred!=pred,js(base,equiv),
                js(base,changed),(pred==answer)&(eq_pred==answer)
            ],dim=-1).reshape(-1,8))
        values=torch.cat(buckets)
        row=dict(task=meta["task"],model=meta["kind"],seed=meta["seed"],gap=gap,count=len(values))
        row.update(zip(["accuracy","changed_accuracy","both_correct","equivalent_accuracy",
                        "equivalent_disagreement","equivalent_js_nats","changed_js_nats","equivalent_both_correct"],
                       values.mean(0).tolist()))
        for col,idx in [("correct",0),("changed_correct",1),("both_correct_count",2),
                        ("equivalent_correct",3),("equivalent_both_correct_count",7)]:
            row[col]=int(values[:,idx].sum())
        rows.append(row)
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    root=Path("results/round2")
    paths=sorted(root.glob("*/metrics.json"))
    if len(paths)!=60:
        raise RuntimeError("the complete 60-run grid is required")
    paths+=sorted(Path("results/adaptive256").glob("*/metrics.json"))
    paths+=sorted(Path("results/matrix256").glob("*/metrics.json"))
    if len(paths)!=78:
        raise RuntimeError("adaptive and matrix checkpoints are required")
    rows=[row for path in paths for row in measure(path.parent)]
    write_rows(root/"paired_interventions.csv",rows)
