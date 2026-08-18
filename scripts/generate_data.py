from __future__ import annotations
import argparse
from collections import Counter
from xfermech.config import load_config
from xfermech.data import generate_dataset,load_dataset,EVENT_NAMES

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    args=ap.parse_args()
    cfg=load_config(args.config)
    path=generate_dataset(cfg["data"]["path"],cfg)
    data=load_dataset(path)
    print("saved:",path)
    for split in ("train","val","test","heldout_train","heldout_test"):
        c=Counter(data[split]["events"].tolist())
        print(split,{EVENT_NAMES[k]:v for k,v in sorted(c.items())})

if __name__=="__main__":
    main()
