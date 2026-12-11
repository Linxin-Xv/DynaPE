"""Resumable Phase 2 driver. Each seed has its own output dirs and logs."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import torch
from train import evaluate, run, save
from phase2_pairs import measure
from model import Decoder


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    for name in ("static","adaptive"):
        cfg=json.loads(Path(f"configs/phase2_{name}.json").read_text())
        if a.seed not in cfg["seeds"]:
            raise ValueError(f"unconfigured seed: {a.seed}")
        for task in cfg["tasks"]:
            for kind in cfg["models"]:
                folder=a.output/f"{task}-{kind}-{a.seed}"
                if not (folder/"metrics.json").exists():
                    print(f"RUN {task} {kind} {a.seed}",flush=True)
                    log_path = folder/"train.json"
                    completed = log_path.exists() and len(json.loads(log_path.read_text()))==cfg["steps"]
                    if completed:
                        saved=json.loads((folder/"manifest.json").read_text())
                        assert (saved["config"],saved["kind"],saved["task"],saved["seed"])==(cfg,kind,task,a.seed)
                        model=Decoder(cfg,kind)
                        ck=torch.load(folder/"checkpoint.pt",map_location="cpu")
                        assert len(ck["logs"])==cfg["steps"]
                        model.load_state_dict(ck["model"])
                        model.eval()
                        val=evaluate(model,cfg,a.seed,task,"validation",cfg["length"])
                        tests=[evaluate(model,cfg,a.seed,task,"test",L) for L in cfg["eval_lengths"]]
                        revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
                        save(folder/"metrics.json",dict(validation=val,test=tests,
                            alpha=[b.pe.rates().detach().tolist() for b in model.blocks],
                            evaluation_revision=revision))
                    else:
                        run(cfg,kind,task,a.seed,a.output,resume=True)
                if not (folder/"pairs.json").exists():
                    model=Decoder(cfg,kind)
                    model.load_state_dict(torch.load(folder/"checkpoint.pt",map_location="cpu")["model"])
                    model.eval()
                    rows=measure(model,cfg,task,a.seed,[256,1024],batches=8)
                    tmp=folder/"pairs.tmp"
                    tmp.write_text(json.dumps(rows,indent=2)+"\n")
                    os.replace(tmp,folder/"pairs.json")
                print(f"DONE {task} {kind} {a.seed}",flush=True)
