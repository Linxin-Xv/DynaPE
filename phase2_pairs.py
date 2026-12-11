"""Paired content interventions, separate from the standard sequence distribution."""
import argparse, csv, json
from pathlib import Path
import torch
from benchmarks import stream
from model import Decoder


def examples(task, length, batch, seed, index, vocab):
    g = stream(seed, "phase2-pairs-v1", task, length, index)
    def rand(high, *shape):
        return torch.randint(high, shape, generator=g)
    r = torch.arange(batch)
    q = length - 2
    if task == "fflm":
        n = length // 2
        x = torch.empty(batch, length, dtype=torch.long)
        x[:, ::2] = 3
        x[:, 1::2] = rand(2,batch,n)
        slot = rand(n-2,batch)
        src = 2*slot+1
        x[r,src-1] = 2
        x[:,q:] = 0
        x[:,q] = 4
        noise_slot = (slot+1+rand(n-2,batch))%(n-1)
        noise = 2*noise_slot+1
        target = x[r,src]
        other = 1-target
        x_noise = x.clone()
        x_noise[r,noise] = 1-x[r,noise]
    elif task == "mqar":
        x = torch.zeros(batch,length,dtype=torch.long)
        for i in range(batch):
            x[i,:6:2] = torch.randperm(vocab//2-1,generator=g)[:3]+1
            x[i,1:6:2] = torch.randperm(vocab//2,generator=g)[:3]+vocab//2
        slot = rand(3,batch)
        src = 2*slot+1
        x[:,q] = x[r,src-1]
        target = x[r,src]
        choices = torch.arange(vocab//2,vocab).expand(batch,-1)
        usable = (choices[:,:,None] != x[:,None,1:6:2]).all(-1)
        other = choices[usable].reshape(batch,-1)[r,rand(vocab//2-3,batch)]
        distractor = (slot+1+rand(2,batch))%3
        noise = 2*distractor+1
        x_noise = x.clone()
        x_noise[r,noise] = other
    else:
        raise ValueError(task)
    x_flip = x.clone()
    x_flip[r,src] = other
    assert (src != noise).all() and (x != x_flip).sum(1).eq(1).all()
    assert (x != x_noise).sum(1).eq(1).all() and (target != other).all()
    return x[:,:q+1],x_flip[:,:q+1],x_noise[:,:q+1],target,other


@torch.inference_mode()
def measure(net, cfg, task, seed, lengths, batches=8):
    rows = []
    for length in lengths:
        n = base_correct = flip_correct = noise_correct = follow = invariant = 0
        for j in range(batches):
            x, x_flip, x_noise, y, yf = examples(task,length,cfg["batch"],seed,j,cfg["vocab"])
            a,b,c = (net(item)[:,-1].argmax(-1) for item in (x,x_flip,x_noise))
            n += len(y)
            base_correct += (a == y).sum().item()
            flip_correct += (b == yf).sum().item()
            noise_correct += (c == y).sum().item()
            follow += ((a == y)&(b == yf)).sum().item()
            invariant += ((a == y)&(c == y)).sum().item()
        rows.append(dict(length=length,n=n,base_correct=base_correct,
                         target_edit_correct=flip_correct,noise_edit_correct=noise_correct,
                         both_target_correct=follow,both_noise_correct=invariant))
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--lengths",nargs="+",type=int,default=[256,1024])
    p.add_argument("--batches",type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(1)
    m=json.loads((a.run/"manifest.json").read_text())
    net=Decoder(m["config"],m["kind"])
    net.load_state_dict(torch.load(a.run/"checkpoint.pt",map_location="cpu")["model"])
    net.eval()
    rows=measure(net,m["config"],m["task"],m["seed"],a.lengths,a.batches)
    temp=a.run/"pairs.tmp"
    with temp.open("w") as file:
        w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    temp.replace(a.run/"pairs.csv")
