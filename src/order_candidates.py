"""Rank structural isomers with a shared precursor mass and competing explanations of fragment peaks."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


@lru_cache(maxsize=16000)
def molecular_formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""


def within_formula(order, formula, signal, ring):
    """Reserve the leading spot and use each formula's existing positions."""
    prior = np.log1p(np.arange(len(signal)))
    evidence = .75 * signal + .25 * np.clip(ring, -2, 2) - prior
    out = order.copy()
    for f in dict.fromkeys(formula):
        slots = [r for r, i in enumerate(order) if r > 0 and f and formula[i] == f]
        if len(slots)>1:
            out[slots] = sorted(order[slots],key=lambda i:-evidence[i])
    return out


def agreed_leader(order, formula, signal, matrix, ring):
    """Require support on both sides of the ensemble before changing the reported structure."""
    if matrix.shape[1] < 12:
        return order
    head = order[0]
    votes = matrix > matrix[head]
    support = (votes[:,:8].sum(1) >= 7) & (votes[:,8:].sum(1) >= 3)
    advantage = signal - signal[head]
    gap = ring - ring[head]
    same = (np.asarray(formula) == formula[head]) & (formula[head] != "")
    merit = advantage - np.log1p(np.arange(len(order))) + .25 * np.clip(gap, -2, 2)
    eligible = same & support & (gap >= -.5) & (merit > 0)
    if not np.any(eligible):
        return order
    chosen = np.argmax(np.where(eligible,merit,-np.inf))
    return np.r_[chosen,order[order != chosen]]


def neutral_target(group):
    h, water = 1.007276467, 18.010564684
    shift = {"[M+H]+":h,"[M+NH4]+":18.03382555,"[M+Na]+":22.989218,
             "[M+K]+":38.963158,"[M-H]-":-h,"[M+CH2O2-H]-":44.998201,
             "[M+Cl]-":34.969402,"[M-H2O+H]+":h-water,
             "[M-2H2O+H]+":h-2*water,"[M-H2O-H]-":-h-water}
    neutral = (group.precursor_mz - group.adduct.map(shift)).dropna()
    return float(neutral.median()) if len(neutral) else np.nan


@lru_cache(maxsize=16000)
def theoretical_mass(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None or Chem.GetFormalCharge(m) != 0:
        return np.nan
    return rdMolDescriptors.CalcExactMolWt(m)


def precursor_errors(seq, group):
    measured = neutral_target(group)
    return np.abs((measured/np.array([theoretical_mass(s) for s in seq])-1)*1e6)


def physical_leader(order, formula, signal, matrix, ring, error):
    """Use precursor accuracy across formulas or distinguishing fragments within a formula."""
    if matrix.shape[1]<12:
        return order
    head=order[0]
    same=np.asarray(formula)==formula[head]
    gains=ring-ring[head]
    winner=matrix>matrix[head]
    endorsed=(winner[:,:8].sum(1)>=6)&(winner[:,8:].sum(1)>=3)
    fragments=same & (gains>.5)
    better_mass=(~same) & (error<=3.) & (error[head]-error>=4.) & (gains>=0.)
    margin=signal-signal[head]
    merit=margin+.35*np.clip(gains,0,2)+.5*better_mass-np.log1p(np.arange(len(order)))
    eligible=endorsed & (fragments|better_mass) & (margin>.5) & (merit>0)
    if not np.any(eligible):
        return order
    pick=np.argmax(np.where(eligible,merit,-np.inf))
    return np.r_[pick,order[order!=pick]]


def rank_structures(variant, original, reference, signal, matrix, ring, formula, error=None):
    by_smiles = {s:j for j,s in enumerate(original)}
    order = np.array([by_smiles[s] for s in reference])
    if variant in ("p2-isomers","p5-fusion"):
        order = within_formula(order,formula,signal,ring)
    if variant=="p3-agreement":
        order = agreed_leader(order,formula,signal,matrix,ring)
    if variant=="p5-fusion":
        order = physical_leader(order,formula,signal,matrix,ring,error)
    return [original[i] for i in order]


def refine_lists(root, comp, votes, variant):
    path = Path(root) / "submission.csv"
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    reference = dict(zip(table.molecule_id,table.smiles))
    scans = pd.read_parquet(Path(comp) / "test.parquet")
    changes = {}
    first = 0
    for mid, group in scans.groupby("molecule_id",sort=False):
        mid = str(mid)
        if mid not in votes:
            continue
        seq, signal, matrix = votes[mid]
        formula = [molecular_formula(s) for s in seq]
        ring = differential_signal(seq,spectrum_groups(group))[1]
        previous = reference[mid].split(";")
        error = precursor_errors(seq,group) if variant=="p5-fusion" else None
        result = rank_structures(variant,seq,previous[:len(seq)],signal,matrix,ring,formula,error)
        changes[mid] = ";".join(result+previous[len(seq):])
        first += int(result[0] != previous[0])
    table["smiles"] = [changes.get(mid,reference[mid]) for mid in table.molecule_id]
    table.to_csv(path,index=False)
    print(variant, "eligible", len(changes), "new leaders", first, flush=True)
