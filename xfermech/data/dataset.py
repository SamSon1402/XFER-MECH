from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from .environment import (
    CanonicalManipulationEnv,
    TRAIN_EMBODIMENTS,
    HELDOUT_EMBODIMENT,
    canonical_to_raw,
)

class PairedTransitionDataset(Dataset):
    """
    Each row is one physical transition represented through every training
    embodiment's raw action interface.
    """
    def __init__(self, states, raw_actions, next_states, events):
        self.states=torch.as_tensor(states,dtype=torch.float32)
        self.raw_actions=torch.as_tensor(raw_actions,dtype=torch.float32)
        self.next_states=torch.as_tensor(next_states,dtype=torch.float32)
        self.events=torch.as_tensor(events,dtype=torch.long)

    def __len__(self): return len(self.states)

    def __getitem__(self,idx):
        return {
            "state":self.states[idx],
            "raw_actions":self.raw_actions[idx],
            "next_state":self.next_states[idx],
            "event":self.events[idx],
        }

class FlatTransitionDataset(Dataset):
    def __init__(self,states,raw_actions,next_states,events):
        self.states=torch.as_tensor(states,dtype=torch.float32)
        self.raw_actions=torch.as_tensor(raw_actions,dtype=torch.float32)
        self.next_states=torch.as_tensor(next_states,dtype=torch.float32)
        self.events=torch.as_tensor(events,dtype=torch.long)

    def __len__(self): return len(self.states)

    def __getitem__(self,idx):
        return {
            "state":self.states[idx],
            "raw_action":self.raw_actions[idx],
            "next_state":self.next_states[idx],
            "event":self.events[idx],
        }

def _sample_state(env,rng):
    s=env.reset()

    # 60% of states intentionally place object 0 near the gripper so that the
    # benchmark contains enough contact/grasp/push transitions.
    if rng.random()<0.60:
        s[3:5]=np.clip(s[:2]+rng.uniform(-0.10,0.10,size=2),-0.8,0.8)
        s[5]=0.0
        s[2]=1.0

    # 15% begin with object 0 attached, creating carry/release examples.
    if rng.random()<0.15:
        s[2]=0.0
        s[3:5]=s[:2]
        s[5]=1.0

    return s.astype(np.float32)

def _sample_canonical_action(s,rng):
    attached=s[5]>0.5
    if attached:
        mode=rng.choice(["carry","release"],p=[0.72,0.28])
        if mode=="release":
            return np.asarray([0.0,0.0,1.0],dtype=np.float32)
        d=rng.uniform(-0.11,0.11,size=2)
        return np.asarray([d[0],d[1],0.0],dtype=np.float32)

    near=np.linalg.norm(s[3:5]-s[:2])<0.18
    if near:
        mode=rng.choice(["push","grasp","contact"],p=[0.50,0.35,0.15])
        if mode=="grasp":
            d=(s[3:5]-s[:2])*0.4
            return np.asarray([d[0],d[1],-1.0],dtype=np.float32)
        if mode=="contact":
            d=(s[3:5]-s[:2])*0.4
            return np.asarray([d[0],d[1],0.0],dtype=np.float32)
        d=rng.uniform(-0.11,0.11,size=2)
        return np.asarray([d[0],d[1],0.0],dtype=np.float32)

    d=rng.uniform(-0.11,0.11,size=2)
    return np.asarray([d[0],d[1],0.0],dtype=np.float32)

def _generate_paired(n,num_objects,seed):
    rng=np.random.default_rng(seed)
    states=[]
    raw=[]
    next_states=[]
    events=[]

    env=CanonicalManipulationEnv(num_objects=num_objects,seed=seed)
    for _ in range(n):
        s=_sample_state(env,rng)
        ca=_sample_canonical_action(s,rng)
        env.set_state(s)
        sn,event=env.step_canonical(ca)

        actions=[]
        for emb in TRAIN_EMBODIMENTS:
            ra=canonical_to_raw(emb,ca)
            ra += rng.normal(0.0,0.003,size=3).astype(np.float32)
            actions.append(ra)

        states.append(s)
        raw.append(actions)
        next_states.append(sn)
        events.append(event)

    return {
        "states":np.asarray(states,dtype=np.float32),
        "raw_actions":np.asarray(raw,dtype=np.float32),
        "next_states":np.asarray(next_states,dtype=np.float32),
        "events":np.asarray(events,dtype=np.int64),
    }

def _generate_heldout(n,num_objects,seed):
    rng=np.random.default_rng(seed)
    env=CanonicalManipulationEnv(num_objects=num_objects,seed=seed)
    states=[]; raw=[]; next_states=[]; events=[]

    for _ in range(n):
        s=_sample_state(env,rng)
        ca=_sample_canonical_action(s,rng)
        env.set_state(s)
        sn,event=env.step_canonical(ca)
        ra=canonical_to_raw(HELDOUT_EMBODIMENT,ca)
        ra += rng.normal(0.0,0.003,size=3).astype(np.float32)

        states.append(s); raw.append(ra); next_states.append(sn); events.append(event)

    return {
        "states":np.asarray(states,dtype=np.float32),
        "raw_actions":np.asarray(raw,dtype=np.float32),
        "next_states":np.asarray(next_states,dtype=np.float32),
        "events":np.asarray(events,dtype=np.int64),
    }

def _generate_rollout_episodes(n_episodes,length,num_objects,seed,embodiment):
    rng=np.random.default_rng(seed)
    env=CanonicalManipulationEnv(num_objects=num_objects,seed=seed)
    states=[]; raw=[]; next_states=[]; events=[]; episode_ids=[]

    for ep in range(n_episodes):
        s=env.reset()
        for _ in range(length):
            ca=_sample_canonical_action(s,rng)
            ra=canonical_to_raw(embodiment,ca)
            sn,event=env.step_canonical(ca)

            states.append(s.copy()); raw.append(ra); next_states.append(sn.copy())
            events.append(event); episode_ids.append(ep)
            s=sn

    return {
        "states":np.asarray(states,dtype=np.float32),
        "raw_actions":np.asarray(raw,dtype=np.float32),
        "next_states":np.asarray(next_states,dtype=np.float32),
        "events":np.asarray(events,dtype=np.int64),
        "episode_ids":np.asarray(episode_ids,dtype=np.int64),
    }

def generate_dataset(path,cfg):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    d=cfg["data"]; seed=cfg["seed"]; no=d["num_objects"]

    blocks={
        "train":_generate_paired(d["train_transitions"],no,seed),
        "val":_generate_paired(d["val_transitions"],no,seed+100000),
        "test":_generate_paired(d["test_transitions"],no,seed+200000),
        "heldout_train":_generate_heldout(d["heldout_train_transitions"],no,seed+300000),
        "heldout_test":_generate_heldout(d["heldout_test_transitions"],no,seed+400000),
        "heldout_rollout":_generate_rollout_episodes(
            d["rollout_episodes"],d["rollout_length"],no,seed+500000,HELDOUT_EMBODIMENT
        ),
    }

    payload={"num_objects":np.asarray([no],dtype=np.int64)}
    for name,block in blocks.items():
        for k,v in block.items():
            payload[f"{name}_{k}"]=v
    np.savez_compressed(path,**payload)
    return path

def load_dataset(path):
    z=np.load(path)
    out={"num_objects":int(z["num_objects"][0])}
    paired_keys=["states","raw_actions","next_states","events"]
    for split in ("train","val","test"):
        out[split]={k:z[f"{split}_{k}"] for k in paired_keys}
    flat_keys=["states","raw_actions","next_states","events"]
    for split in ("heldout_train","heldout_test"):
        out[split]={k:z[f"{split}_{k}"] for k in flat_keys}
    out["heldout_rollout"]={
        k:z[f"heldout_rollout_{k}"]
        for k in ("states","raw_actions","next_states","events","episode_ids")
    }
    return out
