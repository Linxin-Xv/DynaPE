"""Re-evaluate a saved model on the deterministic split without optimizer updates."""
import argparse
import json
from pathlib import Path
import torch
from model import Decoder
from train import evaluate, resolve_device

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--lengths",type=int,nargs="+",required=True)
    p.add_argument("--split",choices=["validation","test"],default="validation")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args=p.parse_args()
    torch.set_num_threads(1)
    meta=json.loads((args.run/"manifest.json").read_text())
    net=Decoder(meta["config"],meta["kind"])
    net.load_state_dict(torch.load(args.run/"checkpoint.pt",map_location="cpu")["model"])
    net.to(resolve_device(args.device)).eval()
    print(json.dumps([evaluate(net,meta["config"],meta["seed"],meta["task"],args.split,L)
                      for L in args.lengths],indent=2))
