from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .common import MLP,weighted_state_loss
from xfermech.data.environment import TRAIN_EMBODIMENTS

class ActionAdapter(nn.Module):
    def __init__(self,raw_dim,latent_dim,hidden_dim):
        super().__init__()
        self.net=MLP(raw_dim,latent_dim,hidden_dim,depth=3)

    def forward(self,a):
        return self.net(a)

class SharedMechanismWorldModel(nn.Module):
    """
    One adapter per training embodiment, one shared latent-conditioned world model.
    """
    model_type="xfermech"

    def __init__(
        self,
        state_dim,
        action_dim=3,
        latent_dim=16,
        hidden_dim=128,
        adapter_hidden_dim=48,
        lambda_align=0.8,
        lambda_latent_norm=0.002,
        use_alignment=True,
        **_,
    ):
        super().__init__()
        self.state_dim=state_dim
        self.action_dim=action_dim
        self.latent_dim=latent_dim
        self.hidden_dim=hidden_dim
        self.adapter_hidden_dim=adapter_hidden_dim
        self.lambda_align=lambda_align
        self.lambda_latent_norm=lambda_latent_norm
        self.use_alignment=use_alignment

        self.adapters=nn.ModuleDict({
            emb:ActionAdapter(action_dim,latent_dim,adapter_hidden_dim)
            for emb in TRAIN_EMBODIMENTS
        })
        self.dynamics=MLP(state_dim+latent_dim,state_dim,hidden_dim,depth=4)

    def encode(self,embodiment,raw_action):
        return self.adapters[embodiment](raw_action)

    def predict_with_latent(self,state,z):
        return self.dynamics(torch.cat([state,z],dim=-1))

    def predict(self,state,raw_action,embodiment):
        z=self.encode(embodiment,raw_action)
        return self.predict_with_latent(state,z)

    def paired_forward(self,state,raw_actions,next_state):
        # raw_actions: [B,E,3], in TRAIN_EMBODIMENTS order
        zs=[]; preds=[]
        for i,emb in enumerate(TRAIN_EMBODIMENTS):
            z=self.encode(emb,raw_actions[:,i])
            pred=self.predict_with_latent(state,z)
            zs.append(z); preds.append(pred)

        zstack=torch.stack(zs,dim=1)
        pstack=torch.stack(preds,dim=1)

        target=next_state.unsqueeze(1).expand_as(pstack)
        loss_state=weighted_state_loss(pstack,target)

        zmean=zstack.mean(dim=1,keepdim=True)
        loss_align=((zstack-zmean)**2).mean()
        loss_norm=(zstack**2).mean()

        total=loss_state+self.lambda_latent_norm*loss_norm
        if self.use_alignment:
            total=total+self.lambda_align*loss_align

        return {
            "pred_next_states":pstack,
            "latents":zstack,
            "loss_state":loss_state,
            "loss_align":loss_align,
            "loss_latent_norm":loss_norm,
            "loss_total":total,
        }

    def make_transfer_adapter(self):
        return ActionAdapter(self.action_dim,self.latent_dim,self.adapter_hidden_dim)

class ScratchWorldModel(nn.Module):
    model_type="scratch"

    def __init__(self,state_dim,action_dim=3,hidden_dim=128,**_):
        super().__init__()
        self.state_dim=state_dim
        self.action_dim=action_dim
        self.net=MLP(state_dim+action_dim,state_dim,hidden_dim,depth=4)

    def forward(self,state,raw_action,next_state=None):
        pred=self.net(torch.cat([state,raw_action],dim=-1))
        out={"pred_next_state":pred}
        if next_state is not None:
            out["loss_total"]=weighted_state_loss(pred,next_state)
        return out

    @torch.no_grad()
    def predict(self,state,raw_action):
        return self.forward(state,raw_action)["pred_next_state"]
