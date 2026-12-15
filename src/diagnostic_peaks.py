"""Contrast isomer candidates using peaks that separate their predicted fragments."""
from functools import lru_cache
import numpy as np
from rdkit import Chem


@lru_cache(maxsize=2048)
def cut_products(smiles):
    mol = Chem.MolFromSmiles(smiles)
    table = Chem.GetPeriodicTable()
    h = 1.007825032
    atoms = [table.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * h
             for a in mol.GetAtoms()]
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    graph = [[] for _ in atoms]
    for i, (a,b) in enumerate(edges):
        graph[a].append((b,i))
        graph[b].append((a,i))
    rings = [frozenset(j for j, ring in enumerate(mol.GetRingInfo().BondRings()) if i in ring)
             for i in range(len(edges))]
    total = sum(atoms)
    first, second = set(), set()
    # An acyclic edge separates two components. Two ring edges with identical
    # membership in the cycle basis also constitute a cut.
    for i, (a,b) in enumerate(edges):
        partner = [j for j in range(i) if rings[j] == rings[i]] if rings[i] else [-1]
        for j in partner:
            stack, seen = [a], {a}
            while stack:
                u = stack.pop()
                for v,k in graph[u]:
                    if k != i and k != j and v not in seen:
                        stack.append(v)
                        seen.add(v)
            if b in seen:
                continue
            mass = sum(atoms[k] for k in seen)
            for p in (mass, total-mass):
                if p > 20:
                    (first if j < 0 else second).add(round(p,5))
    one = np.array(sorted(first))[:,None]
    two = np.array(sorted(second))[:,None]
    return (np.sort((one + [-h,h]).ravel()),
            np.sort((one + [0,h-18.010565,-h-18.010565]).ravel()),
            np.sort((two + [-2*h,0,2*h]).ravel()))


def proximity(products, mz, width):
    if not len(products):
        return np.zeros_like(mz)
    ix = np.searchsorted(products, mz)
    err = np.minimum(abs(products[np.maximum(ix-1,0)]-mz),
                     abs(products[np.minimum(ix,len(products)-1)]-mz))
    return np.exp(-.5 * np.square(err / width))


def differential_signal(smiles, groups):
    candidates = [cut_products(s) for s in smiles]
    score = np.zeros((2,len(candidates)))
    for mass, weight, tolerance in groups:
        width = tolerance * .65
        hits = np.asarray([[proximity(products, mass, width) for products in row] for row in candidates])
        simple = np.maximum(hits[:,0], .6 * hits[:,1])
        rich = np.maximum(simple, .65 * hits[:,2])
        for j, support in enumerate((simple, rich)):
            shared = support.mean(0)
            # Ubiquitous peaks have limited value for discriminating positional isomers.
            signal = (support - shared) @ (weight * np.sqrt(np.maximum(1 - shared, 0)))
            score[j] += signal
    score /= max(1, len(groups))
    return score / np.maximum(score.std(axis=1, keepdims=True), .045)
