from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from xfermech.config import load_config
from xfermech.data import load_dataset,FlatTransitionDataset
from xfermech.engine import load_shared_checkpoint,adapt_new_adapter
from xfermech.metrics import heldout_metrics_shared,rollout_metrics_shared
from xfermech.utils import get_device,save_json

def fds(split,idx=None):
    if idx is None:
        idx=np.arange(len(split["states"]))
    return FlatTransitionDataset(
        split["states"][idx],split["raw_actions"][idx],split["next_states"][idx],split["events"][idx]
    )

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--checkpoint",required=True)
    args=ap.parse_args()

    cfg=load_config(args.config); device=get_device()
    model,_=load_shared_checkpoint(args.checkpoint,device)
    data=load_dataset(cfg["data"]["path"])
    train=data["heldout_train"]; test_ds=fds(data["heldout_test"])

    rng=np.random.default_rng(cfg["seed"]+888)
    perm=rng.permutation(len(train["states"]))
    rows=[]

    for shots in cfg["transfer"]["shot_counts"]:
        idx=perm[:min(shots,len(perm))]
        adapter=adapt_new_adapter(
            model,fds(train,idx),
            cfg["transfer"]["adapter_epochs"],
            cfg["transfer"]["adapter_learning_rate"],
            device,
            seed=cfg["seed"]+shots,
        )
        m=heldout_metrics_shared(model,adapter,test_ds,device,cfg["training"]["batch_size"])
        m.update(rollout_metrics_shared(
            model,adapter,data["heldout_rollout"],device,
            cfg["transfer"]["rollout_horizons"],
            cfg["transfer"]["max_rollout_starts"],
        ))
        row={"shots":shots,**m}; rows.append(row)
        print(row)

    out=Path(args.checkpoint).parent/"transfer_metrics.json"
    save_json(rows,out)
    pd.DataFrame(rows).to_csv(Path(args.checkpoint).parent/"transfer_metrics.csv",index=False)

if __name__=="__main__":
    main()
