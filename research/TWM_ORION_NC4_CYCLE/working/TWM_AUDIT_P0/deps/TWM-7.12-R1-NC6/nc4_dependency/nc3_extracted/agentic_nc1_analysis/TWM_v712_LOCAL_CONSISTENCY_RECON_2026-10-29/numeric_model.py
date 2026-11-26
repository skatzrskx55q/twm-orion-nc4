"""Independent reimplementation of the lost numeric-precondition idea.
Only neural scorer in inference. No oracle, legality predicate or mask filtering.
The original 2026-10-29 numeric_precondition weights/code are unavailable; this is not a bit-identical recovery.
"""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from factor_model import load_factor

class NumericConfidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(14,96),nn.GELU(),nn.Linear(96,96),nn.GELU(),nn.Linear(96,1))
    def forward(self,x):return self.net(x).flatten()


def numerical_features(unary):
    """Raw typed law attributes and two generic normalized stock occupancies;
    neither numeric legal decisions nor binary comparisons are computed.
    unary comes from the existing neural factorized model's features.
    """
    return torch.cat((unary,unary[:,0:1]/unary[:,1:2].clamp_min(1/16),
                      unary[:,2:3]/unary[:,3:4].clamp_min(1/16)),dim=1)

class ReconstructedNumericModel(nn.Module):
    def __init__(self,local,numeric,lam):
        super().__init__();self.local=local;self.numeric=numeric;self.lam=float(lam)
        for p in self.parameters():p.requires_grad_(False)
        self.eval()
    def score_from_data(self,data):
        original,unary,pair,bits,pp=data
        local_logits=self.local.score_cached(data)
        numeric_logits=self.numeric(numerical_features(unary))
        return local_logits-self.lam*(bits@F.softplus(-numeric_logits))
    def selection(self,world):
        with torch.no_grad():
            data,loc=self.local.data(world)
            ix=int(self.score_from_data(data).argmax())
            return tuple(loc[j] for j in range(len(loc)) if ix&(1<<j))

def load_reconstruction(seed,root):
    root=Path(root);local=load_factor(root/'checkpoints'/f'factorized_{seed}.pt',root/'project'/'checkpoints_v711'/f'checkpoint_{seed}.pt')
    ck=torch.load(root/'checkpoints'/f'numeric_reconstructed_{seed}.pt',map_location='cpu',weights_only=True)
    net=NumericConfidence();net.load_state_dict(ck['model']);net.eval()
    return ReconstructedNumericModel(local,net,ck['lambda_train_only'])
