"""Independent non-normal 2D generator analysis, FP64. No training."""
from pathlib import Path
import numpy as np
import torch
from matplotlib import pyplot as plt
from analysis import finish,write_rows


def main():
    folder=Path("figures/matrix")
    folder.mkdir(parents=True,exist_ok=True)
    examples={"rotation":(0.,0.,.1),"isotropic":(.02,.02,.1),
              "anisotropic":(.001,.04,.1),"overdamped":(.001,.04,.005)}
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,(a,b,w) in examples.items():
        G=torch.tensor([[-a,-w],[w,-b]],dtype=torch.float64)
        eig=torch.linalg.eigvals(G)
        nonnormal=(G.T@G-G@G.T).norm().item()
        axes[0].scatter(eig.real,eig.imag,label=name)
        norms=[]
        for t in (0,1,8,16,32,64,128,256,512,1024,2048,4096):
            P=torch.linalg.matrix_exp(t*G)
            sv=torch.linalg.svdvals(P)
            ev=torch.linalg.eigvals(P)
            norms.append(sv[0])
            rows.append(dict(model=name,t=t,alpha_x=a,alpha_y=b,omega=w,nonnormal=nonnormal,
                             generator_radius=eig.abs().max().item(),generator_abscissa=eig.real.max().item(),
                             propagator_radius=ev.abs().max().item(),max_sv=sv[0].item(),min_sv=sv[1].item(),
                             condition_number=(sv[0]/sv[1]).item() if sv[1]>0 else None,
                             condition_resolved=bool(sv[1]>torch.finfo(P.dtype).eps*sv[0]),
                             max_entry=P.abs().max().item(),min_abs_entry=P.abs().min().item()))
        axes[1].plot([r["t"] for r in rows if r["model"]==name],norms,label=name)
    axes[0].set(xlabel="Real",ylabel="Imaginary",title="Generator eigenvalues")
    axes[1].set(xlabel="Position",ylabel="Largest singular value",yscale="log",title="Evolution operator")
    for ax in axes:
        ax.legend(fontsize=8)
    write_rows(folder/"operators.csv",rows)
    finish(fig,folder,"spectrum")


if __name__=="__main__":
    main()
