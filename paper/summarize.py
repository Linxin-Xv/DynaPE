"""Run from paper/ with the train.py output directory as argument."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

cfg = json.loads(Path("pilot.json").read_text())
names = ["RoPE", "MultiScale", "Hybrid", "Low-Protect", "Selective-Decay", "Dual-Clock"]
groups = ["erase", "rewrite", "retained"]
with open("counts.csv", "w") as f, open("rows.tex", "w") as tex:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["model", "seed", "length", "correct", "total"] +
                    [g+s for g in groups for s in ("_correct", "_total")])
    for name, kind in zip(names, cfg["models"], strict=True):
        scores = []
        for seed in cfg["seeds"]:
            path = Path(sys.argv[1]) / f"selective_forget-{kind}-{seed}"
            tests = json.loads((path/"metrics.json").read_text())["test"]
            assert [r["length"] for r in tests] == [32, 128]
            for r in tests:
                counts = [r["memory_counts"][g] for g in groups]
                assert list(map(sum, zip(*counts))) == [r["correct"], 768]
                writer.writerow([kind, seed, r["length"], r["correct"], r["count"],
                                 *sum(counts, [])])
            scores.append([r["accuracy"]*100 for r in tests] + [100*a/b for a,b in counts])
        cells = [f"{st.mean(col):.2f}" + (rf" $\pm$ {st.stdev(col):.2f}" if i<2 else "")
                 for i,col in enumerate(zip(*scores))]
        print(name, *cells, sep=" & ", end=r" \\"+"\n", file=tex)
