"""CASMI mass-feasibility reranker with pure NumPy tree inference.

The model JSON is exported from the three LightGBM LambdaRank models on the
supercomputer. This module intentionally has no LightGBM dependency so it can run
inside the offline Kaggle notebook before the virtual-natural-product tier.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.warning")
H_MASS = 1.00782503223
E_MASS = 0.000548579909
NA_MASS = 22.9897692820
ADDUCT_OFFSETS = {"[M+H]+": H_MASS - E_MASS, "[M+Na]+": NA_MASS - E_MASS}


def zscore(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(float(v.std()), 0.02)


def score_features(v):
    v = np.asarray(v, dtype=np.float64)
    e = np.exp(v - v.max())
    return np.column_stack([v - v.mean(), zscore(v), v - v.max(),
                            e / e.sum(), np.full(len(v), v.std())])


@lru_cache(maxsize=20000)
def candidate_info(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    if any(a.GetIsotope() for a in mol.GetAtoms()) or mol.GetNumHeavyAtoms() > 60:
        return None
    frags = []
    for b in list(mol.GetBonds()):
        if b.GetIsAromatic() or b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        try:
            broken = Chem.FragmentOnBonds(mol, [b.GetIdx()], addDummies=False)
            for f in Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=False):
                frags.append(float(rdMolDescriptors.CalcExactMolWt(f)))
        except Exception:
            pass
    for ring in mol.GetRingInfo().AtomRings():
        rb = []
        for i in range(len(ring)):
            b = mol.GetBondBetweenAtoms(ring[i], ring[(i + 1) % len(ring)])
            if b is not None:
                rb.append(b.GetIdx())
        for i in range(len(rb)):
            for j in range(i + 1, len(rb)):
                try:
                    broken = Chem.FragmentOnBonds(mol, [rb[i], rb[j]], addDummies=False)
                    for f in Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=False):
                        frags.append(float(rdMolDescriptors.CalcExactMolWt(f)))
                except Exception:
                    pass
    frags = np.round(np.asarray(frags[:64], dtype=np.float64), 6)
    return dict(mass=float(Descriptors.ExactMolWt(mol)), frags=np.unique(frags))


def _near(sorted_values, x, ppm=20.0):
    tol = abs(x) * ppm * 1e-6
    return (np.searchsorted(sorted_values, x - tol, side="left"),
            np.searchsorted(sorted_values, x + tol, side="right"))


def peak_support(peak, cand):
    mz, intensity, adduct, neutral, precursor = peak
    frags = cand["frags"]
    if adduct not in ADDUCT_OFFSETS or not len(frags):
        return 0
    h = np.arange(-2, 3, dtype=np.float64) * H_MASS
    direct = (frags[:, None] + ADDUCT_OFFSETS[adduct] + h[None, :]).ravel()
    loss = (cand["mass"] - frags[:, None] + h[None, :]).ravel()
    ids = np.arange(len(direct), dtype=np.int32)
    od = np.argsort(direct)
    ol = np.argsort(loss)
    lo, hi = _near(direct[od], mz)
    a = ids[od][lo:hi]
    lo, hi = _near(loss[ol], precursor - mz)
    b = ids[ol][lo:hi]
    return int(len(a) if not len(b) else (len(b) if not len(a) else len(np.union1d(a, b))))


def build_features(smiles_list, peaks):
    cands = [candidate_info(s) for s in smiles_list]
    if not cands or any(c is None for c in cands):
        return None
    mz = np.asarray([p[0] for p in peaks], dtype=np.float64)
    w = np.sqrt(np.maximum(np.asarray([p[1] for p in peaks], dtype=np.float64), 0.0))
    W = max(float(w.sum()), 1e-12)
    P = max(len(mz), 1)
    neutral_ref = float(np.median([p[3] for p in peaks]))
    precursor_ref = float(np.median([p[4] for p in peaks]))
    edges = np.asarray([[peak_support(p, c) for p in peaks] for c in cands], dtype=np.float64)
    supports = edges > 0
    med = np.partition(supports.astype(np.float64), (len(cands) - 1) // 2, axis=0)[(len(cands) - 1) // 2]
    kappa = 0.1 * math.log1p(math.exp(10.0))
    coverage = ((supports.astype(np.float64) - med[None, :]).clip(min=0) * kappa * w[None, :]).sum(axis=1) / W
    cand_mass = np.asarray([c["mass"] for c in cands], dtype=np.float64)
    base = zscore(-np.abs(cand_mass - neutral_ref) / np.maximum(cand_mass, 1.0) * 1e6)
    g = base + 0.25 * zscore(coverage)
    mass = []
    for j in range(len(cands)):
        h = supports[j]
        e = edges[j]
        n = float(h.sum())
        exclusive = h & (supports.sum(axis=0) == 1)
        mass.append([
            n, n / P, math.log1p(float(e.sum())), float(e.sum() / n) if n else 0.0,
            float((e == 1).sum() / n) if n else 0.0,
            float((w * h).sum() / W), float((w * exclusive).sum() / W),
            float(exclusive.sum() / P), float((mz * h).sum() / n) if n else 0.0,
            float((w * h * (mz / precursor_ref < 1 / 3)).sum() / W),
            float((w * h * ((mz / precursor_ref >= 1 / 3) & (mz / precursor_ref < 2 / 3))).sum() / W),
            float((w * h * (mz / precursor_ref >= 2 / 3)).sum() / W),
            float((w * h * (mz / precursor_ref >= 0.9)).sum() / W),
        ])
    mass = np.asarray(mass, dtype=np.float64)
    x = np.concatenate([score_features(base), score_features(g), mass,
                        mass - mass.mean(axis=0, keepdims=True)], axis=1).astype(np.float32)
    if x.shape != (len(cands), 36) or not np.isfinite(x).all():
        return None
    return x, base


def _tree_predict(tree, x):
    out = np.empty(len(x), dtype=np.float64)
    for i, row in enumerate(x):
        node = 0
        while not tree[node]["leaf"]:
            n = tree[node]
            node = n["left"] if row[n["feature"]] <= n["threshold"] else n["right"]
        out[i] = tree[node]["value"]
    return out


def load_model(path):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if model.get("format") != "casmi-mass-feasibility-numpy-v1":
        raise ValueError("unsupported mass-feasibility model format")
    if len(model.get("trees", [])) != 3:
        raise ValueError("expected three model seeds")
    return model


def predict(model, x):
    preds = []
    for trees in model["trees"]:
        p = np.zeros(len(x), dtype=np.float64)
        for tree in trees:
            p += _tree_predict(tree, x)
        preds.append(p)
    return np.mean(preds, axis=0)


def query_peaks(group):
    peaks = []
    for r in group.itertuples():
        adduct = str(r.adduct)
        if adduct not in ADDUCT_OFFSETS:
            continue
        try:
            neutral = float(r.precursor_mz) - ADDUCT_OFFSETS[adduct]
            mzs = np.asarray(r.ms2_mzs, dtype=np.float64)
            its = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        except Exception:
            continue
        if not np.isfinite(neutral) or len(mzs) != len(its) or not len(mzs):
            continue
        for mz, it in zip(mzs, its):
            if np.isfinite(mz) and np.isfinite(it) and mz > 0:
                peaks.append((float(mz), float(max(it, 0.0)), adduct, neutral, float(r.precursor_mz)))
    if not peaks:
        return []
    peaks.sort(key=lambda p: -p[1])
    return peaks[:100]


def rerank(submission_path, test_path, model_path, output_path=None, audit_path=None, lock_rank1=False, rank1_margin=None):
    sub = pd.read_csv(submission_path, dtype=str, keep_default_na=False)
    test = pd.read_parquet(test_path, columns=["molecule_id", "adduct", "precursor_mz",
                                               "ms2_mzs", "ms2_normalized_intensities"])
    grouped = {str(k): query_peaks(g) for k, g in test.groupby("molecule_id", sort=False)}
    model = load_model(model_path)
    out = sub.copy()
    audit = dict(status="started", rows=len(sub), supported=0, changed=0, errors=0,
                 skipped=0, lock_rank1=bool(lock_rank1), rank1_margin=rank1_margin, model_sha256=__import__("hashlib").sha256(Path(model_path).read_bytes()).hexdigest())
    for i, r in enumerate(out.itertuples()):
        mid = str(r.molecule_id)
        original = str(r.smiles).split(";")
        try:
            peaks = grouped.get(mid, [])
            if not peaks or not (2 <= len(original) <= 25):
                audit["skipped"] += 1
                continue
            feat = build_features(original, peaks)
            if feat is None:
                audit["skipped"] += 1
                continue
            x, base = feat
            score = base + predict(model, x)
            order = np.argsort(-score, kind="stable")
            if lock_rank1:
                order = np.concatenate([[0], order[order != 0]])
            elif rank1_margin is not None:
                if order[0] == 0 or score[order[0]] - score[0] < float(rank1_margin):
                    order = np.concatenate([[0], order[order != 0]])
            new = [original[j] for j in order]
            audit["supported"] += 1
            if new != original:
                audit["changed"] += 1
                out.at[i, "smiles"] = ";".join(new)
        except Exception as e:
            audit["errors"] += 1
            audit.setdefault("error_samples", []).append({"molecule_id": mid, "error": repr(e)[:200]})
    audit["status"] = "complete"
    if output_path is None:
        output_path = submission_path
    tmp = str(output_path) + ".mf_tmp"
    out.to_csv(tmp, index=False)
    __import__("os").replace(tmp, output_path)
    if audit_path:
        Path(audit_path).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[mass-feasibility-numpy]", audit, flush=True)
    return audit
