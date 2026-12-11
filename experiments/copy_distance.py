"""First output token under edits to the true source and the training-distance source."""
import json
from pathlib import Path
import torch
from analysis import write_rows
from benchmarks import batch
from model import Decoder


@torch.inference_mode()
def measure(folder):
    meta=json.loads((folder/"manifest.json").read_text())
    net=Decoder(meta["config"],meta["kind"])
    net.load_state_dict(torch.load(folder/"checkpoint.pt")["model"])
    net.eval()
    rows=[]
    for L in (256,512,1024,4096):
        query=(L-1)//2
        lag_index=query-127
        totals=torch.zeros(6,dtype=torch.long)
        for i in range(16):
            x,_,_=batch("copy",L,4,meta["seed"],"copy-lag-diagnostic",i)
            x=x[:,:query+1]
            def edited(index):
                z=x.clone()
                z[:,index]=8+(z[:,index]-8+1)%56
                return z
            src=edited(0)
            lag=edited(lag_index)
            def predict(z):
                return net(z)[:,-1].argmax(1)
            base=predict(x)
            after_src=predict(src)
            after_lag=after_src if lag_index==0 else predict(lag)
            gold=base==x[:,0]
            match=base==x[:,lag_index]
            totals+=torch.stack([gold,match,gold&(after_src==src[:,0]),
                                match&(after_lag==lag[:,lag_index]),after_src!=base,after_lag!=base]).sum(1)
        row=dict(model=meta["kind"],seed=meta["seed"],length=L,query=query,lag_index=lag_index,count=64)
        row.update(zip(("true_hits","lag_hits","true_pair_correct","lag_pair_correct",
                        "true_edit_changes","lag_edit_changes"),totals.tolist()))
        rows.append(row)
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    records=[]
    for kind in ("rope","xpos","multiscale","hybrid"):
        for seed in (42,123,2026):
            records.extend(measure(Path(f"results/copy256/copy-{kind}-{seed}")))
    write_rows(Path("figures/suite/copy_lag.csv"),records)
