from __future__ import annotations
import argparse
from pathlib import Path
from xfermech.config import load_config
from xfermech.data import generate_dataset,load_dataset,PairedTransitionDataset
from xfermech.engine import build_shared,train_shared
from xfermech.utils import set_seed,get_device,ensure_dir

def pds(split):
    return PairedTransitionDataset(split["states"],split["raw_actions"],split["next_states"],split["events"])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--model",choices=["xfermech","shared_noalign"],default="xfermech")
    ap.add_argument("--run-name",default=None)
    args=ap.parse_args()

    cfg=load_config(args.config); set_seed(cfg["seed"]); device=get_device()
    path=Path(cfg["data"]["path"])
    if not path.exists(): generate_dataset(path,cfg)
    data=load_dataset(path)

    tr,va=pds(data["train"]),pds(data["val"])
    model=build_shared(args.model,tr.states.shape[1],cfg)
    run_dir=ensure_dir(Path("runs")/(args.run_name or f"{args.model}_run"))
    train_shared(model,tr,va,cfg,run_dir,device)
    print("checkpoint:",run_dir/"best.pt")

if __name__=="__main__":
    main()
