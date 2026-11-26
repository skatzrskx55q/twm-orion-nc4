"""Exploratory factorized NEURAL energy correction on frozen original v7.11.
Inference uses raw rule and binding metadata only, no legality, teacher or oracle.
Each mask gets the learned sum of unary rule energies + pairwise interactions.
"""
from pathlib import Path
import torch
from torch import nn
from twm_v711.model import load as load_baseline
from twm_v76.world import single_cases
from twm_v75.world import enumerate_bindings

class FactorEnergy(nn.Module):
    def __init__(self,base,hidden=64):
        super().__init__()
        self.base=base
        for p in self.base.parameters():p.requires_grad_(False)
        self.base.eval()
        self.unary=nn.Sequential(nn.Linear(12,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,1))
        self.pair=nn.Sequential(nn.Linear(10,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,1))
        for head in (self.unary[-1],self.pair[-1]):
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)

    def train(self,mode=True):
        super().train(mode);self.base.eval();return self

    def make_features(self,w,locations):
        s=w.state;pos={ent:i for i,ent in enumerate(s.entities)}
        cases=single_cases(w)
        spec=[];uf=[]
        for j,k in locations:
            c=cases[j];u,v,_=list(enumerate_bindings(c))[k];law=c.law
            a=pos[u];b=pos[v];amt=law.amount
            mode=[int(law.mode==p) for p in ('transfer','consume','produce')]
            # The model sees stocks and rule amounts as raw numbers; the features
            # DO NOT calculate feasibility, fit thresholds or mask disallowed actions.
            uf.append([s.stocks[a]/16.,s.capacities[a]/16.,s.stocks[b]/16.,s.capacities[b]/16.,amt/16.,
                *mode,float(w.proposals[j].priority)/6.,float(law.relation_add),
                float((law.effect_predicate,u,v) in s.facts),1.0])
            spec.append((a,b,law.effect_predicate,bool(law.relation_add),float(w.proposals[j].priority),law.mode))
        pairs=[];pairids=[]
        for i in range(len(spec)):
            for j in range(i+1,len(spec)):
                a,b,key,add,p,mode=spec[i];c,d,key2,add2,q,mode2=spec[j]
                pairs.append([float(a==c),float(b==d),float(a==d),float(b==c),
                    float(key==key2 and a==c and b==d),float(add==add2),
                    (p-q)/6.,float(mode==mode2),float(key==key2),1.0])
                pairids.append((i,j))
        n=len(spec);mask=torch.arange(1<<n,dtype=torch.long)
        idx=torch.arange(n,dtype=torch.long)
        bits=((mask[:,None] >> idx[None,:])&1).float()
        pp=torch.stack([bits[:,i]*bits[:,j] for i,j in pairids],dim=1) if pairids else torch.zeros((1<<n,0))
        return (torch.tensor(uf,dtype=torch.float32), torch.tensor(pairs,dtype=torch.float32).reshape(-1,10),bits,pp)

    @torch.no_grad()
    def data(self,w):
        b,res,rel,loc=self.base.features(w)
        logits=self.base.energies(b,res,rel)
        unary,pair,bits,pp=self.make_features(w,loc)
        return (logits.detach(),unary,pair,bits,pp),loc

    def score_cached(self,data):
        logits,u,p,bits,pp=data
        score=logits+bits@self.unary(u).flatten()
        if p.shape[0]:score=score+pp@self.pair(p).flatten()
        return score

    def selection(self,w):
        with torch.no_grad():
            data,loc=self.data(w)
            ix=int(self.score_cached(data).argmax())
        return tuple(loc[j] for j in range(len(loc)) if ix&(1<<j))


def load_factor(path,base_path):
    model=FactorEnergy(load_baseline(str(base_path)))
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model']);model.eval()
    return model
