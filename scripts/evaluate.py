from __future__ import annotations
import argparse
from pathlib import Path
from xfermech.config import load_config
from xfermech.data import load_dataset,PairedTransitionDataset
from xfermech.engine import load_shared_checkpoint
from xfermech.metrics import seen_prediction_metrics,latent_alignment_metrics,nearest_centroid_probe
from xfermech.utils import get_device,save_json

def pds(split):
    return PairedTransitionDataset(split["states"],split["raw_actions"],split["next_states"],split["events"])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--checkpoint",required=True)
    args=ap.parse_args()

    cfg=load_config(args.config); device=get_device()
    model,_=load_shared_checkpoint(args.checkpoint,device)
    data=load_dataset(cfg["data"]["path"])
    tr,te=pds(data["train"]),pds(data["test"])

    metrics=seen_prediction_metrics(model,te,device,cfg["training"]["batch_size"])
    am_tr=latent_alignment_metrics(model,tr,device,cfg["training"]["batch_size"])
    am_te=latent_alignment_metrics(model,te,device,cfg["training"]["batch_size"])

    metrics.update({
        "paired_latent_distance":am_te["paired_latent_distance"],
        "paired_cosine_similarity":am_te["paired_cosine_similarity"],
        "event_probe_accuracy":nearest_centroid_probe(
            am_tr["probe_latents"],am_tr["probe_events"],
            am_te["probe_latents"],am_te["probe_events"],
        ),
    })
    save_json(metrics,Path(args.checkpoint).parent/"seen_metrics.json")
    print(metrics)

if __name__=="__main__":
    main()
