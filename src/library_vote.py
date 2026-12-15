"""One-to-one spectral matches in the P2 experimental library."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


@lru_cache(maxsize=16000)
def reference_key(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    Chem.RemoveStereochemistry(molecule)
    molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
    return Chem.MolToInchiKey(molecule)[:14]


def peak_profile(mz, intensity, precursor):
    mass = np.asarray(mz,dtype=float)
    height = np.asarray(intensity,dtype=float)
    mask = (mass > 20) & (mass < precursor-.75) & (height > 0)
    idx = np.flatnonzero(mask)
    if len(idx) < 5:
        return None
    idx = idx[np.argsort(-height[idx],kind="stable")[:48]]
    idx = idx[np.argsort(mass[idx])]
    prob = height[idx] / height[idx].sum()
    return mass[idx],prob


def compare_peaks(query, library):
    """Use sqrt cosine and entropy similarity. A peak can only contribute once."""
    x,p = query
    y,q = library
    right = np.searchsorted(x,y)
    a = np.maximum(right-1,0)
    b = np.minimum(right,len(x)-1)
    near = np.where(np.abs(x[a]-y) <= np.abs(x[b]-y),a,b)
    idx = np.flatnonzero(np.abs(x[near]-y) <= np.maximum(.005,15e-6*y))
    if len(idx) < 5:
        return 0.,0.,0
    idx = idx[np.argsort(-q[idx],kind="stable")]
    _, unique = np.unique(near[idx],return_index=True)
    idx = idx[unique]
    u,v = p[near[idx]],q[idx]
    cosine = np.sqrt(u*v).sum()
    entropy = .5 * (u*np.log2(1+v/u)+v*np.log2(1+u/v)).sum()
    return float(cosine),float(entropy),len(idx)


def read_references(directory):
    table = pd.read_parquet(Path(directory)/"p2_speclib_meta.parquet")
    adduct = table.adduct.replace({"[M+HCOO]-":"[M+CH2O2-H]-"}).to_numpy()
    precursor = table.precursor_mz.to_numpy()
    order = np.argsort(precursor)
    with np.load(Path(directory)/"p2_speclib_peaks.npz") as archive:
        mz,weights,offsets = (archive[k] for k in ("mz","w","offs"))
    return dict(precursor=precursor,order=order,mass=precursor[order],adduct=adduct,
                smiles=table.smiles.to_numpy(),source=table.source.to_numpy(),
                mz=mz,weights=weights,offsets=offsets)


def collect_matches(group, library, exclude=(), independent=False):
    matches = []
    for i, row in enumerate(group.itertuples(index=False)):
        precursor = float(row.precursor_mz)
        profile = peak_profile(row.ms2_mzs,row.ms2_normalized_intensities,precursor)
        if profile is None:
            continue
        width = max(.006,precursor*18e-6)
        lo,hi = np.searchsorted(library["mass"],[precursor-width,precursor+width])
        for idx in library["order"][lo:hi]:
            if library["adduct"][idx]!=row.adduct or library["source"][idx] in exclude:
                continue
            a,b=library["offsets"][idx:idx+2]
            test=peak_profile(library["mz"][a:b],library["weights"][a:b].astype(float)**2,library["precursor"][idx])
            if test is None:
                continue
            cos,ent,hits=compare_peaks(profile,test)
            sim=.5*(cos+ent)
            if hits<5 or sim<.58 or (independent and cos>=.995):
                continue
            smi=library["smiles"][idx]
            if isinstance(smi,str) and smi:
                matches.append((i,smi,sim,hits,idx))
    return matches


def shortlist(matches, identity):
    # Repeated appearances of the same spectrum do not constitute independent confirmation.
    by_structure = {}
    for scan,smi,sim,hits,idx in matches:
        key=identity(smi)
        if key:
            by_structure.setdefault(key,[]).append((sim,hits,scan,smi,idx))
    ranked = []
    for key, rows in by_structure.items():
        best = max(rows)
        corroboration = max((s for s,h,i,_,j in rows if i!=best[2] and j!=best[4]),default=0.)
        rank = best[0] + .25*max(0.,corroboration-.6)
        ranked.append((rank,key,best[3],best[0],best[1],corroboration))
    return sorted(ranked,reverse=True)


def apply_match(sequence, proposals, identity, promote=False, votes=None):
    if not proposals:
        return sequence
    value,key,smi,sim,hits,second = proposals[0]
    gap = value - (proposals[1][0] if len(proposals)>1 else .58)
    if gap<.04 or sim<.75 or hits<6:
        return sequence
    position = 1 if sim>=.85 and hits>=8 else 4
    chosen=next((i for i,s in enumerate(sequence) if identity(s)==key),None)
    if promote and chosen and second>=.78 and gap>=.10 and sim>=.89 and hits>=10:
        items,signal,members = votes
        x,y = items.index(sequence[chosen]),items.index(sequence[0])
        if signal[x]>signal[y] and np.mean(members[x]>members[y]) >= .5:
            position=0
    if chosen is not None and chosen<=position:
        return sequence
    output=list(sequence)
    if chosen is not None:
        smi=output.pop(chosen)
    output.insert(position,smi)
    return output[:25]


def compare_references(root, comp, assets, active, variant):
    table=pd.read_csv(Path(root)/"submission.csv",dtype=str,keep_default_na=False)
    before=dict(zip(table.molecule_id,table.smiles))
    lib=read_references(next(Path(assets).rglob("p2_speclib_meta.parquet")).parent)
    spectra=pd.read_parquet(Path(comp)/"test.parquet")
    updates={}
    leaders=0
    for mid,group in spectra.groupby("molecule_id",sort=False):
        mid=str(mid)
        if mid not in active:
            continue
        current=before[mid].split(";")
        options=shortlist(collect_matches(group,lib),reference_key)
        result=apply_match(current,options,reference_key,promote=variant=="p4-references",votes=active[mid])
        if result!=current:
            updates[mid]=";".join(result)
            leaders+=int(result[0]!=current[0])
    table["smiles"]=[updates.get(mid,before[mid]) for mid in table.molecule_id]
    table.to_csv(Path(root)/"submission.csv",index=False)
    print("Experimental library updates",len(updates),"leaders",leaders,flush=True)
