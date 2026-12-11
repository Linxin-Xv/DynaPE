"""Static equal-weight block dynamics, exact minima without enumerating all pairs."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from positional import Dynamics


def write_rows(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def finish(fig,folder,name):
    fig.tight_layout()
    for ext in ("png","svg","pdf"):
        fig.savefig(folder/f"{name}.{ext}")
    plt.close(fig)


def theoretical(folder):
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    summary=[]
    for kind in ("rope","xpos","fixed","multiscale","hybrid"):
        pe=Dynamics(kind,1,32)
        w=pe.omega.numpy().astype(float)
        a=pe.rates()[0].numpy().astype(float)
        gaps=np.arange(4096)[:,None]
        z=np.exp(gaps*(-a+1j*w))
        for d,row in enumerate(z):
            rows.append(dict(model=kind,distance=d,kernel=row.real.mean(),
                             min_sv=np.abs(row).min(),max_sv=np.abs(row).max(),
                             trajectory_real=row[0].real,trajectory_imag=row[0].imag))
        for L in (64,128,256,512,1024,2048,4096):
            # ||P(n)-P(m)|| for fixed gap decreases with m for every block.
            gap=gaps[1:L]
            energy=np.abs(z[1:L]-1)**2*np.exp(-2*(L-1-gap)*a)
            delta=np.sqrt(energy.mean(axis=1))
            summary.append(dict(model=kind,length=L,min_separation=delta.min(),
                                minimizing_gap=int(delta.argmin()+1),
                                generator_abscissa=-a.min(),generator_radius=np.abs(-a+1j*w).max(),
                                propagator_radius=np.exp(-a.min()),
                                condition_number=np.exp((a.max()-a.min())*(L-1)),
                                max_transient_norm=1.))
    write_rows(folder/"distance.csv",rows)
    write_rows(folder/"spectra.csv",summary)
    for name,x,y,xlabel,ylabel in [
        ("kernel","distance","kernel","Causal distance","Mean relative block trace / 2"),
        ("trajectory","trajectory_real","trajectory_imag","Real coordinate","Imaginary coordinate"),
        ("singular_values","distance","min_sv","Position","Smallest singular value"),
        ("separation","length","min_separation","Context length","Exact minimum separation")]:
        fig,ax=plt.subplots()
        for kind in ("rope","xpos","fixed","multiscale","hybrid"):
            data=[r for r in (summary if x=="length" else rows) if r["model"]==kind]
            if name=="trajectory":
                data=data[:48]
            ax.plot([r[x] for r in data],[r[y] for r in data],label=kind)
        if name in ("separation","singular_values"):
            ax.set_yscale("log")
        ax.set(xlabel=xlabel,ylabel=ylabel,title="Theory • "+name.replace("_"," "))
        ax.legend()
        finish(fig,folder,name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    theoretical(p.parse_args().output)
