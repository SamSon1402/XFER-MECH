from __future__ import annotations
from pathlib import Path
import json, random
import numpy as np
import torch
import yaml

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ensure_dir(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def save_json(obj, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def save_yaml(obj, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = {k:v for k,v in obj.items() if not str(k).startswith("_")}
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(clean, f, sort_keys=False)
