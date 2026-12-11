"""Execute locked round 2 config. Seed shards can run independently."""
import argparse
import json
from pathlib import Path
import torch
from train import run

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--config",choices=["round2","adaptive256","copy256","symbolic256","matrix256","duration256"],default="round2")
    args=p.parse_args()
    cfg=json.loads((Path("configs")/f"{args.config}.json").read_text())
    if args.seed not in cfg["seeds"]:
        p.error("seed outside the registered design")
    torch.set_num_threads(1)
    for task in cfg["tasks"]:
        for kind in cfg["models"]:
            run(cfg,kind,task,args.seed,Path("results")/args.config,args.resume)
