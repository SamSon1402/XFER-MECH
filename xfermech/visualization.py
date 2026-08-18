from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .data.environment import EVENT_NAMES

def pca2(x):
    x=x-x.mean(axis=0,keepdims=True)
    _,_,vt=np.linalg.svd(x,full_matrices=False)
    return x@vt[:2].T

def plot_latents(latents,events,path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    xy=pca2(latents)
    fig,ax=plt.subplots(figsize=(7,6))
    for e in np.unique(events):
        m=events==e
        ax.scatter(xy[m,0],xy[m,1],s=12,alpha=0.55,label=EVENT_NAMES[int(e)])
    ax.set_xlabel("PCA 1"); ax.set_ylabel("PCA 2"); ax.legend(markerscale=1.5)
    fig.tight_layout(); fig.savefig(p,dpi=180); plt.close(fig)

def plot_transfer_curve(rows,path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,5))
    methods=sorted(set(r["method"] for r in rows))
    for m in methods:
        sub=sorted([r for r in rows if r["method"]==m],key=lambda r:r["shots"])
        ax.plot([r["shots"] for r in sub],[r["mse"] for r in sub],marker="o",label=m)
    ax.set_xscale("log",base=2)
    ax.set_xlabel("Held-out calibration transitions")
    ax.set_ylabel("Held-out MSE")
    ax.legend()
    fig.tight_layout(); fig.savefig(p,dpi=180); plt.close(fig)
