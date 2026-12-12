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


def resolve_device(request="auto"):
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device auto or install CUDA-enabled PyTorch.")
    return torch.device(request)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


@torch.no_grad()
def evaluate(net,c,seed,task,split,L):
    device = next(net.parameters()).device
    correct = count = exact = loss = free = free_exact = 0
    violations = missed = false_alarms = 0
    free_samples = free_tokens = 0
    distances = {}
    memory = {}
    start = time.perf_counter()
    for j in range(c["eval_batches"]):
        x,y,d = batch(task,L,c.get("eval_batch_size",c["batch"]),seed,c.get("stream_prefix","")+split,j,c["vocab"],c["pairs"])
        # Keep per-distance accounting on CPU, decoding and loss on the model device.
        inputs = x.to(device)
        logits = net(inputs)
        pred = logits.argmax(-1).cpu()
        hit = pred==y
        loss += F.cross_entropy(logits.flatten(0,1), y.to(device).flatten(),reduction="sum").item()
        mask = d>=0
        if task == "selective_forget":
            from round3_tasks import memory_masks
            for name, group in memory_masks(x, c["pairs"]).items():
                a, b = memory.get(name, (0, 0))
                memory[name] = (a + hit[group].sum().item(), b + group.sum().item())
        if task=="goal":
            violations += (y[mask]==1).sum().item()
            missed += ((y[mask]==1)&(pred[mask]!=1)).sum().item()
            false_alarms += ((y[mask]==0)&(pred[mask]==1)).sum().item()
        correct += hit[mask].sum().item()
        count += mask.sum().item()
        exact += (hit|~mask).all(1).sum().item()
        for gap in d[mask].unique().tolist():
            a,b = distances.get(gap,(0,0))
            distances[gap] = (a+hit[d==gap].sum().item(), b+(d==gap).sum().item())
        free_batches = c.get("free_batches_by_length",{}).get(str(L),c["eval_batches"])
        if task in ("copy","reverse","variable_copy") and j<free_batches:
            free_samples += x.size(0)
            targets = mask[0].nonzero().flatten()
            n = len(targets)
            first = targets[0].item()
            free_tokens += n * x.size(0)
            out,cache = net(inputs[:,:first+1],return_cache=True)
            generated = []
            for k in range(n):
                token = out[:,-1:].argmax(-1)
                generated.append(token)
                if k+1<n:
                    out,cache = net(token,cache=cache,return_cache=True)
            hits = torch.cat(generated,1).cpu()==y[:,first:first+n]
            free += hits.sum().item()
            free_exact += hits.all(1).sum().item()
    samples = c.get("eval_batch_size",c["batch"])*c["eval_batches"]
    return dict(length=L,loss=loss/(samples*(2*(L//2)-1) if task=="fflm_lm" else count),
                accuracy=correct/count,exact=exact/samples,correct=correct,count=count,
                free_samples=free_samples,free_accuracy=free/free_tokens if free_samples else None,
                free_exact=free_exact/free_samples if free_samples else None,
                **({"memory_counts": memory} if memory else {}),
                distances=distances,seconds=time.perf_counter()-start,
                goal_counts=dict(violations=violations,missed=missed,false_alarms=false_alarms) if task=="goal" else None)


def run(c,kind,task,seed,root,resume,device="auto"):
    device = resolve_device(device)
    path = root/f"{task}-{kind}-{seed}"
    path.mkdir(parents=True,exist_ok=resume)
    torch.manual_seed(seed)
    net = Decoder(c,kind).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=c["lr"],weight_decay=c["weight_decay"])
    config = dict(config=c,kind=kind,task=task,seed=seed,
                  commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  torch=torch.__version__,python=sys.version,platform=platform.platform(),
                  threads=torch.get_num_threads(),device=str(device),precision="fp32",
                  parameters=sum(p.numel() for p in net.parameters()),
                  pe_parameters=sum(p.numel() for name,p in net.named_parameters()
                                    if ".pe." in name or ".step_" in name))
    checkpoint = path/"checkpoint.pt"
    manifest = path/"manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        history = previous.pop("device_history", [])
        old_device = previous.pop("device")
        if previous != {k:v for k,v in config.items() if k != "device"}:
            raise ValueError("resume manifest mismatch")
        if old_device != str(device):
            history.append(old_device)
        if history:
            config["device_history"] = history
    logs=[]
    if resume and checkpoint.exists():
        ck = torch.load(checkpoint, map_location="cpu")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        logs=ck["logs"]
    save(manifest, config)
    try:
        for i in range(len(logs),c["steps"]):
            start=time.perf_counter()
            x,y,_=batch(task,c["length"],c["batch"],seed,c.get("stream_prefix","")+"train",i,c["vocab"],c["pairs"])
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits=net(x)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
            scale_cost = 0.
            if kind in ("adaptive_time","adaptive_spiral"):
                scale_cost = torch.stack([b.scale_penalty for b in net.blocks]).mean()
                (loss+c["scale_weight"]*scale_cost).backward()
            else:
                loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),c["clip"],error_if_nonfinite=True)
            opt.step()
            logs.append(dict(update=i+1,loss=loss.item(),gradient_norm=norm.item(),
                             tokens=x.numel(),seconds=time.perf_counter()-start))
            if kind in ("adaptive_time","adaptive_spiral"):
                logs[-1]["scale_penalty"] = scale_cost.item()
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
    parser.add_argument("--config",default="configs/round3_full.json", help="default: configs/round3_full.json")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per training run")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args=parser.parse_args()
    device = resolve_device(args.device)
    print("Training device:", device, torch.cuda.get_device_name(device) if device.type == "cuda" else "")
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    c=json.loads(Path(args.config).read_text())
    for seed in c["seeds"]:
        for task in c["tasks"]:
            for kind in c["models"]:
                print(f"{task} / {kind} / seed {seed} / {c['steps']} updates", flush=True)
                run(c,kind,task,seed,args.output,args.resume,device)
