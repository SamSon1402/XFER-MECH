from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from xfermech.config import load_config
from xfermech.data import generate_dataset,load_dataset,PairedTransitionDataset,FlatTransitionDataset
from xfermech.engine import build_shared,train_shared,adapt_new_adapter,train_scratch
from xfermech.metrics import (
    heldout_metrics_shared,heldout_metrics_scratch,
    rollout_metrics_shared,rollout_metrics_scratch,
    latent_alignment_metrics,
)
from xfermech.utils import set_seed,get_device,ensure_dir,save_json
from xfermech.visualization import plot_transfer_curve

def pds(s): return PairedTransitionDataset(s["states"],s["raw_actions"],s["next_states"],s["events"])
def fds(s,idx=None):
    if idx is None: idx=np.arange(len(s["states"]))
    return FlatTransitionDataset(s["states"][idx],s["raw_actions"][idx],s["next_states"][idx],s["events"][idx])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    args=ap.parse_args()

    cfg=load_config(args.config); set_seed(cfg["seed"]); device=get_device()
    path=Path(cfg["data"]["path"])
    if not path.exists(): generate_dataset(path,cfg)
    data=load_dataset(path)

    trp,vap=pds(data["train"]),pds(data["val"])
    root=ensure_dir("runs/comparison")
    pretrained={}

    for mt in ("shared_noalign","xfermech"):
        set_seed(cfg["seed"])
        model=build_shared(mt,trp.states.shape[1],cfg)
        model,_=train_shared(model,trp,vap,cfg,root/mt,device)
        pretrained[mt]=model

    held_train=data["heldout_train"]
    held_test_ds=fds(data["heldout_test"])
    rng=np.random.default_rng(cfg["seed"]+888)
    perm=rng.permutation(len(held_train["states"]))
    rows=[]

    for shots in cfg["transfer"]["shot_counts"]:
        idx=perm[:min(shots,len(perm))]
        small=fds(held_train,idx)

        for mt,model in pretrained.items():
            adapter=adapt_new_adapter(
                model,small,
                cfg["transfer"]["adapter_epochs"],
                cfg["transfer"]["adapter_learning_rate"],
                device,seed=cfg["seed"]+shots,
            )
            m=heldout_metrics_shared(model,adapter,held_test_ds,device,cfg["training"]["batch_size"])
            r=rollout_metrics_shared(
                model,adapter,data["heldout_rollout"],device,
                cfg["transfer"]["rollout_horizons"],cfg["transfer"]["max_rollout_starts"]
            )
            rows.append({"method":mt,"shots":shots,**m,**r})

        scratch=train_scratch(
            small,trp.states.shape[1],cfg,cfg["transfer"]["scratch_epochs"],device,seed=cfg["seed"]+shots
        )
        m=heldout_metrics_scratch(scratch,held_test_ds,device,cfg["training"]["batch_size"])
        r=rollout_metrics_scratch(
            scratch,data["heldout_rollout"],device,
            cfg["transfer"]["rollout_horizons"],cfg["transfer"]["max_rollout_starts"]
        )
        rows.append({"method":"scratch","shots":shots,**m,**r})

    # alignment summary on seen held-out test pairs
    align={}
    testp=pds(data["test"])
    for mt,model in pretrained.items():
        a=latent_alignment_metrics(model,testp,device,cfg["training"]["batch_size"])
        align[mt]={
            "paired_latent_distance":a["paired_latent_distance"],
            "paired_cosine_similarity":a["paired_cosine_similarity"],
        }

    df=pd.DataFrame(rows)
    df.to_csv(root/"transfer_comparison.csv",index=False)
    save_json(align,root/"alignment.json")
    plot_transfer_curve(rows,root/"transfer_curve.png")
    (root/"summary.md").write_text(
        "# Held-out embodiment transfer\n\n"+df.to_markdown(index=False)
        +"\n\n## Seen-embodiment representation alignment\n\n```json\n"
        +__import__("json").dumps(align,indent=2)+"\n```\n",
        encoding="utf-8"
    )
    print(df.to_string(index=False))
    print("alignment:",align)

if __name__=="__main__":
    main()
