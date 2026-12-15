"""Rerank by elemental mass conservation and adjudicate leading predictions."""
from functools import lru_cache
import numpy as np
from family_rank import family_signals
from subformula import formula_fit


@lru_cache(maxsize=16000)
def neutral_formula(smi):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mol=Chem.MolFromSmiles(smi)
    if mol is None or Chem.GetFormalCharge(mol) or "." in smi:
        return ""
    return rdMolDescriptors.CalcMolFormula(mol)


def score_formulas(seq,scans):
    forms={s:neutral_formula(s) for s in seq}
    values=formula_fit(forms.values(),scans)
    return {s:values[f] for s,f in forms.items() if f in values}


def elemental_tail(seq,fit):
    if len(set(fit.values())) < 2:
        return list(seq)
    default=float(np.median(list(fit.values())))
    order=sorted(range(1,len(seq)),key=lambda j: np.log1p(j)-3.*fit.get(seq[j],default))
    return [seq[0]]+[seq[j] for j in order]


def paired_leader(seq,votes,fit,error,chemical=None):
    original,_,members=votes
    if seq[0]!=original[0] or members.shape[1]<2:
        return seq
    z=family_signals(members)
    delta=z-z[0]
    lift=delta.mean(axis=1)-np.log1p(np.arange(len(z)))
    min_delta=delta.min(axis=1)
    eligible=(min_delta>=1.) & (lift>.5)
    if chemical is not None:
        eligible=(min_delta>=.5) & (lift>0.)
    for j in np.argsort(-lift,kind="stable"):
        pick=original[j]
        if not eligible[j] or pick not in seq or not error(pick)<=4.:
            continue
        if pick in fit and seq[0] in fit and fit[pick]<fit[seq[0]]-.1:
            continue
        if chemical is not None:
            if seq[0] not in chemical or pick not in chemical:
                continue
            a,b=chemical[pick]
            x,y=chemical[seq[0]]
            if a<=x or b<=y:
                continue
        result=list(seq)
        result.remove(pick)
        return [pick]+result
    return seq
