import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
import torch
from torch.nn import functional as F
from benchmarks import batch
from model import Decoder


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


@torch.no_grad()
def evaluate(net,c,seed,task,split,L):
    correct = count = exact = loss = free = free_exact = 0
    distances = {}
    start = time.perf_counter()
    for j in range(c["eval_batches"]):
        x,y,d = batch(task,L,c.get("eval_batch_size",c["batch"]),seed,c.get("stream_prefix","")+split,j,c["vocab"],c["pairs"])
        logits = net(x)
        pred = logits.argmax(-1)
        valid = y!=-100
        hit = pred==y
        loss += F.cross_entropy(logits[valid],y[valid],reduction="sum").item()
        mask = d>=0
        correct += hit[mask].sum().item()
        count += mask.sum().item()
        exact += (hit|~mask).all(1).sum().item()
        for gap in d[mask].unique().tolist():
            a,b = distances.get(gap,(0,0))
            distances[gap] = (a+hit[d==gap].sum().item(), b+(d==gap).sum().item())
        if task in ("copy","reverse"):
            n = (L-1)//2
            out,cache = net(x[:,:n+1],return_cache=True)
            generated = []
            for k in range(n):
                token = out[:,-1:].argmax(-1)
                generated.append(token)
                if k+1<n:
                    out,cache = net(token,cache=cache,return_cache=True)
            hits = torch.cat(generated,1)==y[:,n:2*n]
            free += hits.sum().item()
            free_exact += hits.all(1).sum().item()
    samples = c.get("eval_batch_size",c["batch"])*c["eval_batches"]
    return dict(length=L,loss=loss/(samples*(2*(L//2)-1) if task=="fflm_lm" else count),
                accuracy=correct/count,exact=exact/samples,correct=correct,count=count,
                free_accuracy=free/count if task in ("copy","reverse") else None,
                free_exact=free_exact/samples if task in ("copy","reverse") else None,
                distances=distances,seconds=time.perf_counter()-start)


def run(c,kind,task,seed,root,resume):
    path = root/f"{task}-{kind}-{seed}"
    path.mkdir(parents=True,exist_ok=resume)
    torch.manual_seed(seed)
    net = Decoder(c,kind)
    opt = torch.optim.AdamW(net.parameters(),lr=c["lr"],weight_decay=c["weight_decay"])
    config = dict(config=c,kind=kind,task=task,seed=seed,
                  commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  torch=torch.__version__,python=sys.version,platform=platform.platform(),
                  threads=torch.get_num_threads(),device="cpu",precision="fp32",
                  parameters=sum(p.numel() for p in net.parameters()),
                  pe_parameters=sum(p.numel() for b in net.blocks for p in b.pe.parameters()))
    checkpoint = path/"checkpoint.pt"
    if (path/"manifest.json").exists() and json.loads((path/"manifest.json").read_text())!=config:
        raise ValueError("resume manifest mismatch")
    save(path/"manifest.json",config)
    logs=[]
    if resume and checkpoint.exists():
        ck = torch.load(checkpoint)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        logs=ck["logs"]
    try:
        for i in range(len(logs),c["steps"]):
            start=time.perf_counter()
            x,y,_=batch(task,c["length"],c["batch"],seed,c.get("stream_prefix","")+"train",i,c["vocab"],c["pairs"])
            opt.zero_grad(set_to_none=True)
            logits=net(x)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),c["clip"],error_if_nonfinite=True)
            opt.step()
            logs.append(dict(update=i+1,loss=loss.item(),gradient_norm=norm.item(),
                             tokens=x.numel(),seconds=time.perf_counter()-start))
            if (i+1)%50==0 or i+1==c["steps"]:
                if c.get("validation_interval") and (i+1)%c["validation_interval"]==0:
                    logs[-1]["validation"] = evaluate(net,c,seed,task,"validation",c["length"])
                torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),logs=logs),path/"checkpoint.tmp")
                os.replace(path/"checkpoint.tmp",checkpoint)
                save(path/"train.json",logs)
        net.eval()
        val=evaluate(net,c,seed,task,"validation",c["length"])
        tests=[evaluate(net,c,seed,task,"test",L) for L in c["eval_lengths"]]
        save(path/"metrics.json",dict(validation=val,test=tests,
              alpha=[b.pe.rates().detach().tolist() for b in net.blocks]))
    except Exception:
        (path/"failure.txt").write_text(traceback.format_exc())
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/smoke.json")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    c=json.loads(Path(args.config).read_text())
    for seed in c["seeds"]:
        for task in c["tasks"]:
            for kind in c["models"]:
                run(c,kind,task,seed,args.output,args.resume)
