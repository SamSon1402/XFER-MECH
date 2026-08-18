from __future__ import annotations
import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self,in_dim,out_dim,hidden_dim=128,depth=3):
        super().__init__()
        layers=[]; d=in_dim
        for _ in range(depth-1):
            layers += [nn.Linear(d,hidden_dim),nn.SiLU()]
            d=hidden_dim
        layers.append(nn.Linear(d,out_dim))
        self.net=nn.Sequential(*layers)

    def forward(self,x): return self.net(x)

def weighted_state_loss(pred,target):
    w=torch.ones(target.shape[-1],device=target.device)
    w[2]=0.5
    n=(target.shape[-1]-3)//3
    for i in range(n):
        w[3+3*i+2]=0.5
    return (((pred-target)**2)*w).mean()
