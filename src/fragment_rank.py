"""Rank candidates by their agreement with observed product-ion masses."""
from functools import lru_cache

import numpy as np
from rdkit import Chem


@lru_cache(maxsize=8192)
def fragment_masses(smiles):
    mol = Chem.MolFromSmiles(smiles)
    table = Chem.GetPeriodicTable()
    amounts = [table.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * 1.007825032
               for a in mol.GetAtoms()]
    edges = [[(b.GetOtherAtomIdx(a.GetIdx()), b.IsInRing()) for b in a.GetBonds()] for a in mol.GetAtoms()]
    low = set()
    visited = set()
    total = sum(amounts)

    def walk(i):
        visited.add(i)
        part = amounts[i]
        for other, ring in edges[i]:
            if other not in visited:
                sub = walk(other)
                if not ring:
                    low.add(round(sub, 5))
                    low.add(round(total - sub, 5))
                part += sub
        return part

    walk(0)
    return np.array(sorted(low))


def spectrum_groups(scans):
    groups = []
    for row in scans.itertuples(index=False):
        adduct = row.adduct
        if adduct not in ("[M+H]+", "[M-H]-", "[M+NH4]+", "[M+Na]+", "[M+CH2O2-H]-"):
            continue
        mz = np.asarray(row.ms2_mzs)
        intensity = np.asarray(row.ms2_normalized_intensities)
        keep = (mz > 35) & (mz < row.precursor_mz - 1.5) & (intensity > intensity.max() * .002)
        if not keep.any():
            continue
        ix = np.flatnonzero(keep)
        ix = ix[np.argsort(-intensity[ix])[:50]]
        charge = -1 if adduct.endswith("-") else 1
        offset = 22.989218 if adduct == "[M+Na]+" else 1.007276467 * charge
        weights = np.sqrt(intensity[ix]) * np.sqrt(mz[ix])
        groups.append((mz[ix] - offset, weights / weights.sum(), np.maximum(.003, 12e-6 * mz[ix])))
    return groups


def match_score(smiles, groups):
    masses = fragment_masses(smiles)
    if len(masses) == 0 or not groups:
        return 0.0
    # A single broken bond can be accompanied by a hydrogen transfer or a water loss.
    hydrogen = 1.007825032
    products = np.sort((masses[:, None] + np.array([hydrogen, -hydrogen, 0.,
                                                    hydrogen - 18.010565, -hydrogen - 18.010565])).ravel())
    score = []
    for mz, weights, tol in groups:
        ix = np.searchsorted(products, mz)
        err = np.minimum(np.abs(mz - products[np.maximum(ix - 1, 0)]),
                         np.abs(mz - products[np.minimum(ix, len(products) - 1)]))
        score.append(weights @ np.exp(-.5 * np.square(err / tol)))
    return np.mean(score) / (1 + .008 * len(masses))


def add_fragments(votes, spectra, weight=1.0):
    out = {}
    for mid, scans in spectra.groupby("molecule_id", sort=False):
        mid = str(mid)
        if mid not in votes:
            continue
        seq, neural = votes[mid]
        groups = spectrum_groups(scans)
        scores = np.asarray([match_score(s, groups) for s in seq])
        signal = (scores - scores.mean()) / max(.06, scores.std())
        out[mid] = (seq, np.asarray(neural) + weight * signal)
    return out
