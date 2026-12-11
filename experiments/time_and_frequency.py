"""Recover learned frequencies and observed semantic-clock steps from saved checkpoints."""
import json
from pathlib import Path
import torch
from analysis import write_rows
from benchmarks import batch
from model import Decoder


@torch.inference_mode()
def main():
    out=Path("figures/suite")
    frequencies=[]
    clocks=[]
    for design,kind in [("round2","learnable_freq"),("copy256","learnable_freq"),
                        ("adaptive256","adaptive_time"),("adaptive256","adaptive_spiral"),
                        ("symbolic256","adaptive_spiral")]:
        for path in sorted(Path("results",design).glob(f"*-{kind}-*/manifest.json")):
            meta=json.loads(path.read_text())
            c=meta["config"]
            net=Decoder(c,kind)
            net.load_state_dict(torch.load(path.parent/"checkpoint.pt")["model"])
            net.eval()
            tag=dict(study=design,task=meta["task"],model=kind,seed=meta["seed"])
            if kind=="learnable_freq":
                for layer,b in enumerate(net.blocks):
                    for h,head in enumerate(b.pe.frequencies()):
                        for i,w in enumerate(head):
                            frequencies.append(tag|dict(layer=layer,head=h,plane=i,omega=w.item(),
                                                        initial_omega=b.pe.omega[i].item()))
                continue
            for L in (256,4096):
                x,_,_=batch(meta["task"],L,4,meta["seed"],"clock-characterization",0,c["vocab"],c["pairs"])
                if meta["task"]=="fflm":
                    x=x[:,:-1]
                def record(layer):
                    def hook(b,args):
                        h=b.norm(args[0])
                        steps=.5+torch.sigmoid(h @ b.step_weight+b.step_bias)
                        clocks.append(tag|dict(length=L,layer=layer,positions=steps.numel(),
                                               minimum=steps.min().item(),mean=steps.mean().item(),
                                               maximum=steps.max().item(),sd=steps.std().item()))
                    return hook
                hooks=[b.register_forward_pre_hook(record(i)) for i,b in enumerate(net.blocks)]
                net(x)
                for hook in hooks:
                    hook.remove()
    write_rows(out/"learned_frequencies.csv",frequencies)
    write_rows(out/"observed_clock_steps.csv",clocks)


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
