"""Aggregate completed DynaPE Phase 2 runs without imputing missing jobs."""
from collections import defaultdict
from pathlib import Path
import argparse, csv, hashlib, json, statistics


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No data for {path}")
    with path.open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, out, source, base):
    out.mkdir(parents=True,exist_ok=True)
    records, accuracy, pairs, timing = [], [], [], []
    configs = {k:json.loads((source/f"configs/phase2_{k}.json").read_text()) for k in ("static","adaptive")}
    expected = {(task,model,seed) for c in configs.values()
                for task in c["tasks"] for model in c["models"] for seed in c["seeds"]}
    streams = {}
    seen = set()
    for folder in sorted(root.iterdir()):
        if not (folder/"pairs.json").exists():
            continue
        def read(name):
            return json.loads((folder/name).read_text())
        m, metrics, paired, training = map(read,("manifest.json","metrics.json","pairs.json","train.json"))
        t,k,s = (m[name] for name in ("task","kind","seed"))
        meta=dict(task=t,model=k,seed=s)
        assert (t,k,s) not in seen and (t,k,s) in expected
        seen.add((t,k,s))
        assert len(training)==m["config"]["steps"]
        assert [x["length"] for x in metrics["test"]]==m["config"]["eval_lengths"]
        for x in metrics["test"]:
            assert 0<=x["correct"]<=x["count"] and x["accuracy"]==x["correct"]/x["count"]
            streams.setdefault((t,s,x["length"]),x["distances"])
            assert {a:b[1] for a,b in streams[(t,s,x["length"])].items()} == {a:b[1] for a,b in x["distances"].items()}
            ds=x["distances"]
            accuracy.append(dict(**meta,**{u:x[u] for u in ("length","correct","count","accuracy","exact","loss","seconds")},mean_task_gap=round(sum(int(g)*v[1] for g,v in ds.items())/x["count"],4),max_task_gap=max(map(int,ds))))
        for x in paired:
            assert 0<=x["both_target_correct"]<=min(x["base_correct"],x["target_edit_correct"])<=x["n"]
            assert 0<=x["both_noise_correct"]<=min(x["base_correct"],x["noise_edit_correct"])<=x["n"]
            pairs.append(dict(**meta,**x))
        elapsed=sum(x["seconds"] for x in training)
        timing.append(dict(**meta,parameters=m["parameters"],pe_parameters=m["pe_parameters"],
                           updates=len(training),tokens=sum(x["tokens"] for x in training),
                           seconds=elapsed,tokens_per_second=sum(x["tokens"] for x in training)/elapsed,
                           validation_accuracy=metrics["validation"]["accuracy"],
                           final_train_loss=training[-1]["loss"]))
        records.append(dict(manifest=m,metrics=metrics,pairs=paired,training=training))
    print("verified complete jobs",len(seen),"expected",len(expected),"missing",sorted(expected-seen))
    write_csv(out/"accuracy_by_seed.csv",accuracy)
    write_csv(out/"paired_by_seed.csv",pairs)
    write_csv(out/"runtime_by_seed.csv",timing)
    lookup={(d["task"],d["model"],d["seed"],d["length"]):d["accuracy"] for d in accuracy}
    groups=defaultdict(list)
    for t,k,s in sorted(seen):
        lens=[512,1024,2048,4096]
        long=statistics.mean(lookup[t,k,s,l] for l in lens)
        groups[t,k].append((s,long,lookup[t,k,s,256]))
    comparisons=[]
    for (t,k), group in sorted(groups.items()):
        for s, acc, short in group:
            baseline={b:{seed:(lg,sh) for seed,lg,sh in groups[t,b]}.get(s) for b in ("rope","xpos","multiscale")}
            comparisons.append(dict(task=t,model=k,seed=s,long_accuracy=acc,train_length_accuracy=short,
                        **{f"long_delta_vs_{b}":acc-v[0] if v else None for b,v in baseline.items()},
                        **{f"in_length_delta_vs_{b}":short-v[1] if v else None for b,v in baseline.items()}))
    write_csv(out/"matched_comparisons.csv",comparisons)
    for s in sorted({x["manifest"]["seed"] for x in records}):
        f=out/f"runs-{s}.jsonl"
        with f.open("w") as stream:
            for r in records:
                if r["manifest"]["seed"]==s:
                    stream.write(json.dumps({k:v for k,v in r.items() if k!="training"},separators=(",",":"))+"\n")
    import gzip,io
    with (out/"training-traces.jsonl.gz").open("wb") as target:
        with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as zipped:
            with io.TextIOWrapper(zipped) as stream:
                for r in records:
                    m=r["manifest"]
                    stream.write(json.dumps({**{k:m[k] for k in ("task","kind","seed")},"steps":r["training"]},separators=(",",":"))+"\n")
    hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
            for pattern in ("*.py","configs/*.json","tests/*.py")
            for p in sorted(source.glob(pattern))}
    (out/"provenance.json").write_text(json.dumps(dict(remote_base=base,complete_runs=len(seen),
        expected_runs=len(expected),missing=sorted(expected-seen),source_sha256=hashes),indent=2)+"\n")
    return len(seen)==len(expected)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--remote-base",required=True)
    p.add_argument("--allow-partial",action="store_true")
    a=p.parse_args()
    if not summarize(a.root,a.out,a.source,a.remote_base) and not a.allow_partial:
        raise SystemExit("Some runs are missing; not a final report")
