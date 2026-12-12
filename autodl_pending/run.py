"""Single-GPU runner for a fixed subset of unstarted jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import torch
import experiments as exp
from studies import BASE, fit, save

HERE = Path(__file__).resolve().parent
JOBS = json.loads((HERE/"pending.json").read_bytes())
REFERENCE = {"rope","multiscale","selective_decay"}


def source(name):
    return "verification-v1" if name.split("-")[1] in REFERENCE else "position-baselines"


def execute(root, jobs, device, smoke=False):
    code = hashlib.sha256()
    for path in sorted(HERE.glob("*.py")) + [HERE/"config.json"]:
        code.update(path.read_bytes())
    for index,name in enumerate(jobs,1):
        suite,kind,seed = name.split("-")
        seed = int(seed)
        length = 64 if smoke or suite=="context" else 256
        steps = 2 if smoke else (3000 if suite=="context" else 10000)
        batch = 4 if smoke else BASE["batch"]
        exp.OUT = root/source(name)
        folder = exp.OUT/name
        folder.mkdir(parents=True,exist_ok=True)
        meta = dict(kind=kind,seed=seed,task=suite,steps=steps,length=length,batch=batch,
                    base=BASE,source_sha256=code.hexdigest(),torch=str(torch.__version__))
        manifest = folder/"manifest.json"
        if manifest.exists() and json.loads(manifest.read_bytes())!=meta:
            raise ValueError(f"{name}: code, environment or configuration changed")
        if (folder/"complete.json").exists():
            print("Already finished",name,flush=True)
            continue
        save(manifest,meta)
        save(folder/"device.json",dict(device=torch.cuda.get_device_name(0) if device=="cuda" else "cpu",
                                       cuda=torch.version.cuda))
        print(f"[{index}/{len(jobs)}] {name}",flush=True)
        model = exp.make(kind,seed).to(device)
        fit(model,suite,length,seed,folder,steps,batch,device,monitor=True)
        if suite=="copy":
            exp.evaluate(model,kind,seed,device,smoke)
        else:
            exp.marked_eval(model,kind,seed,device,smoke)
        save(folder/"complete.json",dict(steps=steps))
        del model


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["list","smoke","run","refresh"])
    parser.add_argument("--suite",choices=["context","copy","all"],default="context")
    parser.add_argument("--only",choices=JOBS)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--output",type=Path,default=HERE/"results")
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.action=="refresh":
        local=HERE.parent/"results"
        if not all((local/p).is_dir() for p in ("position-baselines","verification-v1")):
            parser.error("Run refresh on the local training machine only")
        active=[j for j in JOBS if not (local/source(j)/j).exists()]
        save(HERE/"selection.json",active)
        print(len(active),"unstarted jobs in selection.json")
        return
    jobs=JOBS
    if args.selection:
        chosen=json.loads(args.selection.read_bytes())
        if not isinstance(chosen,list) or not set(chosen)<=set(JOBS):
            parser.error("Selection must be a subset of pending.json")
        jobs=[j for j in jobs if j in chosen]
    if args.only:
        jobs=[j for j in jobs if j==args.only]
    elif args.suite!="all":
        jobs=[j for j in jobs if j.startswith(args.suite+"-")]
    if args.action=="list":
        print(*jobs,sep="\n")
        print(len(jobs),"jobs")
        return
    if args.action=="smoke":
        device="cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            mini=[j for j in JOBS if j.endswith("-42") or j.endswith("-27182")]
            execute(root,mini,device,True)
            execute(root,mini,device,True)
            assert len(list(root.glob("*/*/complete.json")))==len(mini)
            print("Smoke passed",device,len(mini))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA required for full training")
    import fcntl
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"runner.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.output,jobs,"cuda")
    print("Finished",len(jobs),"selected jobs")


if __name__=="__main__":
    main()
