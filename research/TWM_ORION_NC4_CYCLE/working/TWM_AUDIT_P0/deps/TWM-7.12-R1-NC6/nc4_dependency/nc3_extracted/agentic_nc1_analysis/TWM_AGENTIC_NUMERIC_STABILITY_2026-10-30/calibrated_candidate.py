"""v7.12-R1-NC1: calibrated neural selection, same weights and architecture."""
from pathlib import Path
import json
from local_candidate import load_local_candidate

HERE=Path(__file__).resolve().parent
CONFIG=json.loads((HERE/"FROZEN_PROTOCOL.json").read_text())

def load_calibrated(seed, parent_root=None):
    """Load existing Local Reconstruction, change ONLY inference numeric penalty weight.
    No oracle, filter, or hard legality constraints on the model inference path.
    """
    root=Path(parent_root) if parent_root else HERE.parent/"TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29"
    model=load_local_candidate(int(seed),root)
    model.lam=float(CONFIG["coefficients"][str(seed)]["lambda_calibrated"])
    return model
