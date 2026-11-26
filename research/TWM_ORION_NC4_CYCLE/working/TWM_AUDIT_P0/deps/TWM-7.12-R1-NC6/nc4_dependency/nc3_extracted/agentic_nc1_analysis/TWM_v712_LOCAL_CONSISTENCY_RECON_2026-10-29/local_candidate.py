"""Train-only local-consistency approximation; no reference functions on inference path."""
from pathlib import Path
import torch
from numeric_model import NumericConfidence,ReconstructedNumericModel
from factor_model import FactorEnergy
from twm_v711.model import load as load_baseline

def load_local_candidate(seed,root):
    root=Path(root)
    orig=root/'project'/'checkpoints_v711'/f'checkpoint_{seed}.pt'
    model=FactorEnergy(load_baseline(str(orig)))
    ck=torch.load(root/'checkpoints'/f'local_reconstructed_{seed}.pt',weights_only=True,map_location='cpu')
    model.load_state_dict(ck['model']);model.eval()
    nc=torch.load(root/'checkpoints'/f'numeric_reconstructed_{seed}.pt',weights_only=True,map_location='cpu')
    numeric=NumericConfidence();numeric.load_state_dict(nc['model']);numeric.eval()
    return ReconstructedNumericModel(model,numeric,nc['lambda_train_only'])
