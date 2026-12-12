"""From repository root: python paper/probe.py OUTPUT_DIR"""
import csv
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import Decoder
from benchmarks import batch

torch.set_num_threads(1)
cfg = json.loads(Path("paper/pilot.json").read_text())
with torch.no_grad(), open("paper/probe.csv", "w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["model","seed","length","copied_event","predicted_null","total"])
    for model in cfg["models"]:
        net = Decoder(cfg, model).eval()
        for seed in cfg["seeds"]:
            path = Path(sys.argv[1])/f"selective_forget-{model}-{seed}"
            net.load_state_dict(torch.load(path/"checkpoint.pt", map_location="cpu", weights_only=True)["model"])
            for r in json.loads((path/"metrics.json").read_text())["test"]:
                length = r["length"]
                copied = null = correct = 0
                for j in range(cfg["eval_batches"]):
                    x,y,_ = batch("selective_forget", length, 4, seed, "paper/test", j)
                    pred = net(x).argmax(-1)[:, -5::2]
                    event = 9 + x[:,9:].ne(0).long().argmax(1)
                    value = x[torch.arange(4), event+2, None]
                    copied += (pred == value).sum().item()
                    null += (pred == 4).sum().item()
                    correct += (pred == y[:, -5::2]).sum().item()
                assert correct == r["correct"]
                writer.writerow([model,seed,length,copied,null,r["count"]])
