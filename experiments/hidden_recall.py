"""FFLM linear readout and attention at the final READ on a held-out intervention."""
import json
import math
from pathlib import Path
import torch
from analysis import write_rows
from experiments.paired_recall import probes
from model import Decoder


@torch.inference_mode()
def extract(net,seed,index,gap):
    x,_,noise,q,answer,_=probes("fflm",seed,gap,index)
    batch=x.size(0)
    seq=torch.cat((x,noise))
    h=net.emb(seq)
    if net.kind=="sinusoidal":
        pos=torch.arange(seq.size(1))
        phase=pos[:,None]*10000**(-torch.arange(0,h.size(-1),2)/h.size(-1))
        h=h+torch.stack((phase.sin(),phase.cos()),-1).flatten(-2)
    states=[h[:,-1]]
    attention=[]
    for layer in net.blocks:
        z=layer.norm(h)
        queries,keys,_=layer.qkv(z).unflatten(-1,(3,layer.heads,-1)).permute(2,0,3,1,4)
        length=seq.size(1)
        coord=torch.arange(length)
        if hasattr(layer,"step_weight"):
            coord=(.5+(z @ layer.step_weight + layer.step_bias).sigmoid()).cumsum(1)-1
        queries=layer.pe.transform(queries[:,:,-1:],coord[...,-1:],length//2)
        keys=layer.pe.transform(keys,coord,length//2,True)
        scores=(queries @ keys.transpose(-1,-2)).squeeze(-2)/math.sqrt(keys.size(-1))
        if net.kind=="alibi":
            slopes=2**(-8*torch.arange(1,layer.heads+1)/layer.heads)
            scores-=slopes[:,None]*(length-1-torch.arange(length))
        scores=scores[:batch]
        weights=scores.softmax(-1)
        target=length-1-gap
        # Compare to the most recent IGNORE bit, for gap 31 or 127.
        attention.append(torch.stack((
            weights[:,:,target],scores[:,:,target]-scores[:,:,length-2],
            -(weights*weights.clamp_min(1e-30).log()).sum(-1)),dim=-1))
        h,_=layer(h,0,0,None)
        states.append(h[:,-1])
    return torch.stack(states),answer.flatten(),torch.stack(attention)


def measure(folder):
    m=json.loads((folder/"manifest.json").read_text())
    net=Decoder(m["config"],m["kind"])
    net.load_state_dict(torch.load(folder/"checkpoint.pt")["model"])
    net.eval()
    records=[]
    for gap in (31,127):
        # Disjoint example indices from the paired stress report and between probe splits.
        chunks=[extract(net,m["seed"],i,gap) for i in range(200,248)]
        y=torch.cat([c[1] for c in chunks]).double()
        feat=torch.cat([c[0][:,:8] for c in chunks],dim=1).double()
        changed=torch.cat([c[0][:,8:] for c in chunks],dim=1).double()
        attn=torch.cat([c[2] for c in chunks[32:]],dim=1).mean((1,2))
        for layer,X in enumerate(feat):
            train,test=X[:256],X[256:]
            mu=train.mean(0)
            sd=train.std(0).clamp_min(1e-6)
            train,test=(train-mu)/sd,(test-mu)/sd
            # Fixed ridge penalty; unpenalized intercept.
            yi=y[:256].mean()
            beta=torch.linalg.solve(train.T@train+torch.eye(X.shape[-1]),train.T@(y[:256]-yi))
            pred=test@beta+yi>.5
            singular=torch.linalg.svdvals(X[256:]-X[256:].mean(0))
            energy=singular.square()
            if energy.sum()>1e-16:
                prob=energy/energy.sum()
                rank=(-torch.special.xlogy(prob,prob).sum()).exp().item()
            else:
                rank=0.
            row=dict(model=m["kind"],seed=m["seed"],gap=gap,layer=layer,train_examples=256,
                     test_examples=128,probe_accuracy=(pred==y[256:]).double().mean().item(),
                     effective_rank=rank,equivalent_cosine=torch.nn.functional.cosine_similarity(
                     X[256:],changed[layer,256:]).mean().item())
            row.update(zip(["target_weight","target_minus_recent_ignore_logit","entropy_nats"],
                           attn[layer-1].tolist() if layer else [None]*3))
            records.append(row)
    return records


if __name__=="__main__":
    torch.set_num_threads(1)
    folders=sorted(Path("results/round2").glob("fflm-*/metrics.json"))
    folders+=sorted(Path("results/adaptive256").glob("fflm-*/metrics.json"))
    if len(folders)!=36:
        raise RuntimeError("all FFLM checkpoints are required")
    write_rows(Path("results/round2/hidden_recall.csv"),[r for p in folders for r in measure(p.parent)])
