from __future__ import annotations
import math
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data.environment import TRAIN_EMBODIMENTS,EVENT_NAMES

def seen_prediction_metrics(model,paired_ds,device,batch_size=512):
    loader=DataLoader(paired_ds,batch_size=batch_size,shuffle=False)
    total_sq=total_n=0; obj_sq=obj_n=0; attach_ok=attach_n=0

    with torch.no_grad():
        for b in loader:
            s=b["state"].to(device); ra=b["raw_actions"].to(device); sn=b["next_state"].to(device)
            for i,emb in enumerate(TRAIN_EMBODIMENTS):
                pred=model.predict(s,ra[:,i],emb)
                err=pred-sn
                total_sq += float((err**2).sum()); total_n += err.numel()
                nobj=(sn.shape[1]-3)//3
                for j in range(nobj):
                    base=3+3*j
                    obj_sq += float((err[:,base:base+2]**2).sum())
                    obj_n += err[:,base:base+2].numel()
                    attach_ok += int(((pred[:,base+2]>0.5)==(sn[:,base+2]>0.5)).sum())
                    attach_n += len(sn)

    return {
        "seen_mse":total_sq/max(total_n,1),
        "seen_object_rmse":math.sqrt(obj_sq/max(obj_n,1)),
        "seen_attachment_accuracy":attach_ok/max(attach_n,1),
    }

def latent_alignment_metrics(model,paired_ds,device,batch_size=512):
    loader=DataLoader(paired_ds,batch_size=batch_size,shuffle=False)
    dists=[]; coss=[]; all_z=[]; all_ev=[]

    with torch.no_grad():
        for b in loader:
            ra=b["raw_actions"].to(device)
            zs=[]
            for i,emb in enumerate(TRAIN_EMBODIMENTS):
                zs.append(model.encode(emb,ra[:,i]))
            z=torch.stack(zs,dim=1)
            mean=z.mean(dim=1,keepdim=True)
            d=((z-mean)**2).mean(dim=-1).sqrt().mean(dim=1)
            dists.extend(d.cpu().tolist())

            for i in range(len(TRAIN_EMBODIMENTS)):
                for j in range(i+1,len(TRAIN_EMBODIMENTS)):
                    cos=torch.nn.functional.cosine_similarity(z[:,i],z[:,j],dim=-1)
                    coss.extend(cos.cpu().tolist())

            all_z.append(z.mean(dim=1).cpu().numpy())
            all_ev.append(b["event"].numpy())

    return {
        "paired_latent_distance":float(np.mean(dists)),
        "paired_cosine_similarity":float(np.mean(coss)),
        "probe_latents":np.concatenate(all_z),
        "probe_events":np.concatenate(all_ev),
    }

def nearest_centroid_probe(train_z,train_y,test_z,test_y):
    centroids={}
    for y in np.unique(train_y):
        centroids[int(y)]=train_z[train_y==y].mean(axis=0)

    labels=sorted(centroids)
    C=np.stack([centroids[y] for y in labels])
    d=((test_z[:,None,:]-C[None,:,:])**2).sum(axis=-1)
    pred=np.asarray([labels[i] for i in d.argmin(axis=1)])
    return float((pred==test_y).mean())

def heldout_metrics_shared(model,adapter,flat_ds,device,batch_size=512):
    loader=DataLoader(flat_ds,batch_size=batch_size,shuffle=False)
    total_sq=total_n=0; obj_sq=obj_n=0; attach_ok=attach_n=0

    with torch.no_grad():
        for b in loader:
            s=b["state"].to(device); a=b["raw_action"].to(device); sn=b["next_state"].to(device)
            z=adapter(a); pred=model.predict_with_latent(s,z)
            err=pred-sn
            total_sq += float((err**2).sum()); total_n += err.numel()
            nobj=(sn.shape[1]-3)//3
            for j in range(nobj):
                base=3+3*j
                obj_sq += float((err[:,base:base+2]**2).sum()); obj_n += err[:,base:base+2].numel()
                attach_ok += int(((pred[:,base+2]>0.5)==(sn[:,base+2]>0.5)).sum()); attach_n += len(sn)

    return {
        "mse":total_sq/max(total_n,1),
        "object_rmse":math.sqrt(obj_sq/max(obj_n,1)),
        "attachment_accuracy":attach_ok/max(attach_n,1),
    }

def heldout_metrics_scratch(model,flat_ds,device,batch_size=512):
    loader=DataLoader(flat_ds,batch_size=batch_size,shuffle=False)
    total_sq=total_n=0; obj_sq=obj_n=0; attach_ok=attach_n=0
    with torch.no_grad():
        for b in loader:
            s=b["state"].to(device); a=b["raw_action"].to(device); sn=b["next_state"].to(device)
            pred=model.predict(s,a); err=pred-sn
            total_sq+=float((err**2).sum()); total_n+=err.numel()

            nobj=(sn.shape[1]-3)//3
            for j in range(nobj):
                base=3+3*j
                obj_sq += float((err[:,base:base+2]**2).sum())
                obj_n += err[:,base:base+2].numel()
                attach_ok += int(((pred[:,base+2]>0.5)==(sn[:,base+2]>0.5)).sum())
                attach_n += len(sn)

    return {
        "mse":total_sq/max(total_n,1),
        "object_rmse":math.sqrt(obj_sq/max(obj_n,1)),
        "attachment_accuracy":attach_ok/max(attach_n,1),
    }

def rollout_metrics_shared(model,adapter,split,device,horizons,max_starts=300):
    out={}
    eps=split["episode_ids"]

    for h in horizons:
        vals=[]; used=0
        for ep in np.unique(eps):
            idx=np.where(eps==ep)[0]
            for local in range(max(0,len(idx)-h+1)):
                if used>=max_starts: break
                j0=idx[local]
                ps=torch.tensor(split["states"][j0],dtype=torch.float32,device=device).unsqueeze(0)
                for k in range(h):
                    j=idx[local+k]
                    a=torch.tensor(split["raw_actions"][j],dtype=torch.float32,device=device).unsqueeze(0)
                    with torch.no_grad():
                        z=adapter(a); ps=model.predict_with_latent(ps,z)
                target=split["next_states"][idx[local+h-1]]
                vals.append(float(np.mean((ps.squeeze(0).cpu().numpy()-target)**2)))
                used+=1
            if used>=max_starts: break
        out[f"rollout_mse_h{h}"]=float(np.mean(vals)) if vals else float("nan")
    return out

def rollout_metrics_scratch(model,split,device,horizons,max_starts=300):
    out={}; eps=split["episode_ids"]
    for h in horizons:
        vals=[]; used=0
        for ep in np.unique(eps):
            idx=np.where(eps==ep)[0]
            for local in range(max(0,len(idx)-h+1)):
                if used>=max_starts: break
                ps=torch.tensor(split["states"][idx[local]],dtype=torch.float32,device=device).unsqueeze(0)
                for k in range(h):
                    j=idx[local+k]
                    a=torch.tensor(split["raw_actions"][j],dtype=torch.float32,device=device).unsqueeze(0)
                    with torch.no_grad(): ps=model.predict(ps,a)
                target=split["next_states"][idx[local+h-1]]
                vals.append(float(np.mean((ps.squeeze(0).cpu().numpy()-target)**2))); used+=1
            if used>=max_starts: break
        out[f"rollout_mse_h{h}"]=float(np.mean(vals)) if vals else float("nan")
    return out
