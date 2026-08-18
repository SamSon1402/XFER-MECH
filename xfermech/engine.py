from __future__ import annotations
from pathlib import Path
import copy
import torch
from torch.utils.data import DataLoader
from .models import SharedMechanismWorldModel,ScratchWorldModel
from .models.common import weighted_state_loss
from .utils import ensure_dir,save_json,save_yaml

def build_shared(model_type,state_dim,cfg):
    use_alignment = model_type=="xfermech"
    model=SharedMechanismWorldModel(
        state_dim=state_dim,
        action_dim=3,
        latent_dim=cfg["model"]["latent_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        adapter_hidden_dim=cfg["model"]["adapter_hidden_dim"],
        lambda_align=cfg["training"]["lambda_align"],
        lambda_latent_norm=cfg["training"]["lambda_latent_norm"],
        use_alignment=use_alignment,
    )
    model.model_type=model_type
    return model

def train_shared(model,train_ds,val_ds,cfg,run_dir,device):
    run_dir=ensure_dir(run_dir)
    save_yaml(cfg,run_dir/"config.yaml")
    t=cfg["training"]

    tr=DataLoader(train_ds,batch_size=t["batch_size"],shuffle=True)
    va=DataLoader(val_ds,batch_size=t["batch_size"],shuffle=False)

    model=model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"])

    best=float("inf"); best_state=None; bad=0; hist=[]

    for epoch in range(1,t["epochs"]+1):
        model.train(); total=count=0
        for b in tr:
            s=b["state"].to(device); ra=b["raw_actions"].to(device); sn=b["next_state"].to(device)
            out=model.paired_forward(s,ra,sn)
            loss=out["loss_total"]
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
            bs=len(s); total += float(loss.detach())*bs; count += bs

        model.eval(); vt=vc=0
        with torch.no_grad():
            for b in va:
                s=b["state"].to(device); ra=b["raw_actions"].to(device); sn=b["next_state"].to(device)
                out=model.paired_forward(s,ra,sn)
                loss=out["loss_state"]
                bs=len(s); vt += float(loss)*bs; vc += bs

        row={"epoch":epoch,"train_loss":total/max(count,1),"val_state_loss":vt/max(vc,1)}
        hist.append(row)
        print(f"epoch={epoch:03d} train={row['train_loss']:.6f} val={row['val_state_loss']:.6f}")

        if row["val_state_loss"]<best:
            best=row["val_state_loss"]; best_state=copy.deepcopy(model.state_dict()); bad=0
        else:
            bad+=1
            if bad>=t["patience"]:
                print("Early stopping.")
                break

    if best_state is not None: model.load_state_dict(best_state)

    ckpt={
        "model_type":model.model_type,
        "model_state":model.state_dict(),
        "state_dim":model.state_dim,
        "config":{k:v for k,v in cfg.items() if not str(k).startswith("_")},
    }
    torch.save(ckpt,run_dir/"best.pt")
    save_json(hist,run_dir/"history.json")
    return model,hist

def load_shared_checkpoint(path,device):
    ckpt=torch.load(path,map_location=device)
    model=build_shared(ckpt["model_type"],ckpt["state_dim"],ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device); model.eval()
    return model,ckpt

def adapt_new_adapter(model,train_ds,epochs,lr,device,seed=0):
    torch.manual_seed(seed)
    adapter=model.make_transfer_adapter().to(device)

    # Shared representation/world dynamics are frozen.
    for p in model.parameters():
        p.requires_grad_(False)

    opt=torch.optim.Adam(adapter.parameters(),lr=lr)
    loader=DataLoader(train_ds,batch_size=min(128,max(1,len(train_ds))),shuffle=True)

    model.eval()
    for _ in range(epochs):
        for b in loader:
            s=b["state"].to(device); a=b["raw_action"].to(device); sn=b["next_state"].to(device)
            z=adapter(a)
            pred=model.predict_with_latent(s,z)
            loss=weighted_state_loss(pred,sn)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    for p in model.parameters():
        p.requires_grad_(True)
    return adapter.eval()

def train_scratch(train_ds,state_dim,cfg,epochs,device,seed=0):
    torch.manual_seed(seed)
    model=ScratchWorldModel(state_dim=state_dim,hidden_dim=cfg["model"]["hidden_dim"]).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["transfer"]["adapter_learning_rate"])
    loader=DataLoader(train_ds,batch_size=min(128,max(1,len(train_ds))),shuffle=True)

    for _ in range(epochs):
        model.train()
        for b in loader:
            s=b["state"].to(device); a=b["raw_action"].to(device); sn=b["next_state"].to(device)
            out=model(s,a,sn)
            opt.zero_grad(set_to_none=True); out["loss_total"].backward(); opt.step()
    return model.eval()
