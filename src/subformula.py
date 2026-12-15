"""Score the product ions that distinguish different candidate elemental formulas."""
import re
from functools import lru_cache
import numpy as np


ATOMS = {
    "C":(12.,2),"H":(1.007825032, -1),"N":(14.003074004,1),"O":(15.99491462,0),
    "P":(30.973761998,1),"S":(31.972071174,0),"F":(18.998403163,-1),
    "Cl":(34.96885268,-1),"Br":(78.9183376,-1),"I":(126.90447,-1),
}


@lru_cache(maxsize=96)
def submasses(formula):
    parts=re.findall(r"([A-Z][a-z]?)([0-9]*)",formula)
    if not parts or any(atom not in ATOMS for atom,_ in parts):
        return None
    if formula!="".join(atom+k for atom,k in parts):
        return None
    composition={atom:int(k or 1) for atom,k in parts}
    h=composition.pop("H",0)
    # Assign H last. A closed-shell ion precursor and its complementary loss
    # each have nonnegative, integral double bond equivalents.
    masses=np.zeros(1)
    valences=np.zeros(1,dtype=np.int32)
    for atom,count in composition.items():
        increments=np.arange(count+1,dtype=np.int32)
        masses=(masses[:,None]+ATOMS[atom][0]*increments).ravel()
        valences=(valences[:,None]+ATOMS[atom][1]*increments).ravel()
    full=valences[-1]-h
    first=np.maximum(0,valences-full-2)
    first+=(first-valences)%2
    last=np.minimum(h,valences+2)
    counts=np.maximum(0,(last-first)//2+1)
    total=int(counts.sum())
    if not total:
        return None
    rows=np.repeat(np.arange(len(counts)),counts)
    hydrogen=first[rows]+2*(np.arange(total)-(np.cumsum(counts)-counts)[rows])
    result=masses[rows]+ATOMS["H"][0]*hydrogen
    result.sort()
    return result


def ion_targets(scans):
    groups=[]
    for r in scans.itertuples(index=False):
        ion=str(r.adduct)
        if not ion.startswith("[M") or "2+" in ion or "2-" in ion:
            continue
        shift={"[M+Na]+":22.989218,"[M+K]+":38.963158}.get(ion,-1.007276467 if ion.endswith("-") else 1.007276467)
        mz=np.asarray(r.ms2_mzs,dtype=np.float64)
        ht=np.asarray(r.ms2_normalized_intensities,dtype=np.float64)
        if not len(mz):
            continue
        ok=np.flatnonzero((mz>35.) & (mz<r.precursor_mz-1.5) & (ht>.002*ht.max()))
        if len(ok)<3:
            continue
        ok=ok[np.argsort(-ht[ok],kind="stable")[:50]]
        weight=np.sqrt(ht[ok])
        weight=np.minimum(weight,3*weight.mean())
        groups.append((mz[ok]-shift,np.maximum(.0018,6.e-6*mz[ok]),weight/weight.sum()))
    if groups:
        return tuple(np.concatenate(v) for v in zip(*groups))
    return None


def formula_fit(formulas, scans):
    """Discount chance matches from formulas with a dense spectrum of submasses."""
    targets=ion_targets(scans)
    if targets is None:
        return {}
    peaks,sigma,prob=targets
    true_and_shifted=np.array([peaks,peaks-.021,peaks+.021])
    fit={}
    for formula in dict.fromkeys(formulas):
        masses=submasses(formula)
        if masses is None:
            continue
        j=np.searchsorted(masses,true_and_shifted)
        dist=np.minimum(np.abs(masses[np.maximum(j-1,0)]-true_and_shifted),
                        np.abs(masses[np.minimum(j,len(masses)-1)]-true_and_shifted))
        likelihood=np.exp(-.5*np.square(dist/sigma))
        quality=likelihood[0]-.5*likelihood[1:].mean(0)
        fit[formula]=float(prob@quality/prob.sum())
    return fit
