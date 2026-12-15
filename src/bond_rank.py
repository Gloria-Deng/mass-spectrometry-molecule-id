"""Compare alternative bond-cleavage explanations using the public PhysBreak ensemble."""
import sys
from pathlib import Path
import numpy as np
import torch


def load_bond_weights(folder):
    import numpy._core.multiarray as multiarray
    kinds = (np.float64,np.float32,np.int64,np.int32,np.bool_,np.object_,np.int16,np.uint8)
    allowed = [multiarray._reconstruct,np.ndarray,np.dtype] + [type(np.dtype(t)) for t in kinds]
    with torch.serialization.safe_globals(allowed):
        return torch.load(Path(folder)/"physbreak_v1_bundle.pt",map_location="cpu",weights_only=True)


def bond_trees(tree, values):
    features = tree["feat"]
    left, right = tree["left"],tree["right"]
    totals = np.zeros(len(values),dtype=np.float64)
    for i in range(len(left)):
        node = np.zeros(len(values),dtype=np.int32)
        active = np.flatnonzero(left[i,node]>=0)
        while active.size:
            here = node[active]
            take_left = values[active,features[i,here]] <= tree["thresh"][i,here]
            node[active] = np.where(take_left,left[i,here],right[i,here])
            active = active[left[i,node[active]]>=0]
        totals += tree["val"][i,node]
    return totals


def centered_bond_scores(values, valid):
    count = np.maximum(valid.sum(axis=1, keepdims=True),1)
    mean = np.where(valid,values,0.).sum(axis=1,keepdims=True)/count
    diff = np.where(valid,values-mean,0.)
    return diff/np.maximum(np.sqrt((diff**2).sum(1,keepdims=True)/count),1.e-6)


@torch.inference_mode()
def score_bonds(folder, x, valid, device="cpu", split="refit"):
    sys.path.insert(0,str(folder))
    import physbreak_model
    weights = load_bond_weights(folder)
    learned = np.zeros(valid.shape,dtype=np.float64)
    networks=weights["st_folds_"+split]
    forests=weights["lgb_folds_"+split]
    for state in networks:
        net = physbreak_model.PhysBreakSetTransformer(in_dim=x.shape[-1],d_model=128,
                                                     n_layers=3,n_heads=4,dropout=0.)
        net.load_state_dict(state)
        net.to(device).eval()
        for i in range(0,len(valid),32):
            inp = torch.as_tensor(x[i:i+32],device=device)
            mask = torch.as_tensor(valid[i:i+32],device=device)
            learned[i:i+32] += net(inp,mask).cpu().numpy()/len(networks)
    trees = np.zeros(valid.shape,dtype=np.float64)
    for model in forests:
        trees[valid] += bond_trees(model,x[valid].astype(np.float64))/len(forests)
    return centered_bond_scores(learned,valid),centered_bond_scores(trees,valid)


def cleavage_comparison(assets, comp, before, votes):
    folder = next(Path(assets).rglob("physbreak_v1_bundle.pt")).parent
    sys.path.insert(0,str(folder))
    import physbreak_features as pf
    import pandas as pd
    pf.ADDUCT_SHIFTS["[M-H2O-H]-"] = -19.017841151
    table = pd.read_parquet(Path(comp)/"test.parquet").rename(
        columns={"ms2_mzs":"mzs","ms2_normalized_intensities":"intensities"})
    ids = []
    x = np.zeros((len(votes),25,pf.N_PHYS_FEATS),dtype=np.float32)
    valid = np.zeros((len(votes),25),dtype=bool)
    for m,g in table.groupby("molecule_id",sort=False):
        m = str(m)
        if m not in votes:
            continue
        seq = before[m]
        row = len(ids)
        x[row,:len(seq)],valid[row,:len(seq)] = pf.extract_slate_phys_features(g.to_dict("records"),seq)
        ids.append(m)
        if len(ids)%50==0:
            print("Physical comparisons",len(ids),flush=True)
    if not ids:
        return {}
    a,b = score_bonds(folder,x,valid,"cuda" if torch.cuda.is_available() else "cpu")
    return {m:{s:(float(a[i,j]),float(b[i,j])) for j,s in enumerate(before[m]) if valid[i,j]}
            for i,m in enumerate(ids)}
