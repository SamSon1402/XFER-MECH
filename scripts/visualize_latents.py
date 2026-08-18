from __future__ import annotations
import argparse
from pathlib import Path
from xfermech.config import load_config
from xfermech.data import load_dataset,PairedTransitionDataset
from xfermech.engine import load_shared_checkpoint
from xfermech.metrics import latent_alignment_metrics
from xfermech.visualization import plot_latents
from xfermech.utils import get_device

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--checkpoint",required=True)
    args=ap.parse_args()

    cfg=load_config(args.config); device=get_device()
    model,_=load_shared_checkpoint(args.checkpoint,device)
    data=load_dataset(cfg["data"]["path"])
    te=data["test"]
    ds=PairedTransitionDataset(te["states"],te["raw_actions"],te["next_states"],te["events"])
    am=latent_alignment_metrics(model,ds,device,cfg["training"]["batch_size"])
    out=Path(args.checkpoint).parent/"latent_pca.png"
    plot_latents(am["probe_latents"],am["probe_events"],out)
    print({
        "paired_latent_distance":am["paired_latent_distance"],
        "paired_cosine_similarity":am["paired_cosine_similarity"],
        "plot":str(out),
    })

if __name__=="__main__":
    main()
