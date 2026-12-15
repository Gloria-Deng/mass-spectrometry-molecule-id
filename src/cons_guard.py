"""Reorder spectrum candidates using three complementary fingerprint predictors.

The default blends standardized model scores with the incoming order. Protected
lists keep their original first candidate. The two promotion modes move a
single challenger to the front when all available models support it.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, MACCSkeys

RDLogger.DisableLog("rdApp.*")

_DISALLOWED_Z = frozenset((14, 32, 33, 50, 51, 80, 82, 83))
_AD_NORM = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
}


class _ResBlockMLP(torch.nn.Module):
    def __init__(self, dim=1024, dropout=0.2):
        super().__init__()
        self.block = torch.nn.Sequential(
            torch.nn.LayerNorm(dim), torch.nn.SiLU(), torch.nn.Dropout(dropout), torch.nn.Linear(dim, dim),
            torch.nn.LayerNorm(dim), torch.nn.SiLU(), torch.nn.Dropout(dropout), torch.nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class _Spec2FPNetMLP(torch.nn.Module):
    def __init__(self, in_dim=2002, hidden=1024, out_dim=2215):
        super().__init__()
        self.proj = torch.nn.Linear(in_dim, hidden)
        self.blocks = torch.nn.Sequential(_ResBlockMLP(hidden), _ResBlockMLP(hidden), _ResBlockMLP(hidden))
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.head(self.blocks(self.proj(x)))


def _discover_first(patterns, search_roots=("/kaggle/input",)):
    for pat in patterns:
        for root in search_roots:
            hits = sorted(glob.glob(os.path.join(root, "**", pat), recursive=True))
            if hits:
                return Path(hits[0])
    return None


def _z(arr):
    arr = np.asarray(arr, dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return None
    sd = float(arr[ok].std())
    if sd <= 1e-8:
        return None
    out = np.zeros_like(arr)
    out[ok] = (arr[ok] - float(arr[ok].mean())) / sd
    return out


def blend_order(signal, weight, lock_k):
    positions = np.arange(len(signal))
    prior = 1.0 / (4.0 + positions)
    combined = prior + weight * 0.05 * np.clip(signal, -2.5, 2.5)
    rest = np.argsort(-combined[lock_k:], kind="stable") + lock_k
    return positions[:lock_k].tolist() + rest.tolist()


def apply_guard(work="/kaggle/working", comp_dir=None, search_roots=("/kaggle/input",),
                mode="blanket", thresh=0.0, weight=0.25, lock_k=0, max_mols=None,
                protected_leaders=(), score_callback=None):
    t0 = time.time()
    work_p = Path(work)
    sub_p = work_p / "submission.csv"
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    if comp_dir is None:
        comp_dir = _discover_first(["enveda-CASMI26-molecule-id-mass-spectra/test.parquet"], search_roots).parent
    comp_p = Path(comp_dir)
    test_df = pd.read_parquet(
        comp_p / "test.parquet",
        columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev",
                 "ms2_mzs", "ms2_normalized_intensities"],
    )
    test_df["molecule_id"] = test_df["molecule_id"].astype(str)
    groups = {m: g for m, g in test_df.groupby("molecule_id", sort=False)}

    s2_p = _discover_first(["spec2fp_best.pt"], search_roots)
    d_p = _discover_first(["dreams_np_best.pt"], search_roots)
    v3_p = _discover_first(["spec2fp_v3_best.pt"], search_roots)
    bits_p = _discover_first(["casmi26-v2-pool/fp_bits.npy", "fp_bits.npy"], search_roots)
    chem_p = _discover_first(["casmi26-v4b-models/code/casmi/chem.py"], search_roots)
    v3mod_p = _discover_first(["v15_spec_models.py"], search_roots)
    if any(x is None for x in (s2_p, d_p, v3_p, bits_p, chem_p, v3mod_p)):
        return {"status": "missing_assets", "found": [str(x) for x in (s2_p, d_p, v3_p, bits_p, chem_p, v3mod_p)]}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s2_model = _Spec2FPNetMLP().to(dev)
    s2_model.load_state_dict(torch.load(s2_p, map_location=dev, weights_only=True))
    s2_model.eval()

    sys.path.insert(0, str(chem_p.parent.parent))
    sys.path.insert(0, str(v3mod_p.parent))
    from casmi import chem as cchem, fpnet6
    import v15_spec_models as v15m

    BIT = np.asarray(np.load(bits_p, mmap_mode="r"))
    ck3 = torch.load(v3_p, map_location="cpu", weights_only=True)
    s2v3 = v15m.Spec2FPNetV3(in_dim=ck3["in_dim"], hidden=ck3["hidden"], nbits=ck3["nbits"],
                             n_blocks=ck3["n_blocks"], emb_dim=ck3["emb_dim"]).to(dev)
    s2v3.load_state_dict({k: v.float() for k, v in ck3["state_dict"].items()})
    s2v3.eval()
    bank_d = fpnet6.ModelBank([str(d_p)], device=dev)

    fp2215_cache, f10_cache = {}, {}

    def fp2215(smi):
        if smi not in fp2215_cache:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                fp2215_cache[smi] = None
            else:
                arr = np.zeros(2215, np.float32)
                DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048), arr[:2048])
                DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), arr[2048:])
                fp2215_cache[smi] = arr
        return fp2215_cache[smi]

    def f10(smi):
        if smi not in f10_cache:
            try:
                rf = cchem.raw_fingerprint(smi)
                f10_cache[smi] = rf[BIT].astype(np.float32) if rf is not None else None
            except Exception:
                f10_cache[smi] = None
        return f10_cache[smi]

    rows = {str(m): raw for m, raw in zip(sub["molecule_id"].astype(str), sub["smiles"])}
    new = dict(rows)
    moved = 0
    changed_first = 0
    scored = 0
    with torch.inference_mode():
        for k, (mid, grp) in enumerate(groups.items()):
            if max_mols is not None and k >= max_mols:
                break
            if mid not in rows:
                continue
            cands = [x for x in str(rows[mid]).split(";") if x][:25]
            if len(cands) < 2:
                continue
            vecs2, pms, pis, prs, ads, mds, ces, items6 = [], [], [], [], [], [], [], []
            for r in grp.itertuples(index=False):
                mz = np.asarray(r.ms2_mzs, np.float32).ravel()
                it = np.asarray(r.ms2_normalized_intensities, np.float32).ravel()
                kk = min(mz.size, it.size); mz, it = mz[:kk], it[:kk]
                ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (mz <= float(r.precursor_mz) + 2.0) & (it > 0.0)
                mz, it = mz[ok], it[ok]
                if mz.size == 0 or it.max() <= 0:
                    continue
                it = it / float(it.max()); kp = it >= 0.005; mz, it = mz[kp], it[kp]
                if mz.size == 0:
                    continue
                vv = np.zeros(2002, np.float32); amp = np.sqrt(it)
                np.maximum.at(vv[:1000], np.clip(mz.astype(np.int32), 0, 999), amp)
                nl = float(r.precursor_mz) - mz; vnl = (nl >= 0.0) & (nl < 1000.0)
                if np.any(vnl):
                    np.maximum.at(vv[1000:2000], np.clip(nl[vnl].astype(np.int32), 0, 999), amp[vnl])
                vv[-2] = float(r.precursor_mz) / 1000.0
                vv[-1] = -1.0 if ("neg" in str(r.ionization_mode).lower() or str(r.adduct).endswith("-")) else 1.0
                vecs2.append(vv)
                ad = _AD_NORM.get(str(r.adduct), str(r.adduct))
                pol = 1 if ("pos" in str(r.ionization_mode).lower() or ad.endswith("+")) else -1
                cp = v15m.clean_peaks_100(np.asarray(r.ms2_mzs, np.float32),
                                          np.asarray(r.ms2_normalized_intensities, np.float32), float(r.precursor_mz))
                if cp is not None:
                    pms.append(cp[0]); pis.append(cp[1]); prs.append(float(r.precursor_mz))
                    ads.append(int(cchem.adduct_index(ad))); mds.append(1 if pol > 0 else 0)
                    cea = np.atleast_1d(np.asarray(getattr(r, "collision_energy_ev", []), np.float32)); cea = cea[np.isfinite(cea)]
                    ces.append(float(cea.mean()) if cea.size else 0.0)
                pm6, pi6 = fpnet6.prep_peaks(np.asarray(r.ms2_mzs, np.float32),
                                             np.asarray(r.ms2_normalized_intensities, np.float32), float(r.precursor_mz))
                cea6 = np.atleast_1d(np.asarray(getattr(r, "collision_energy_ev", []), np.float32)); cea6 = cea6[np.isfinite(cea6)]
                items6.append(dict(mz=pm6, it=pi6, prec=float(r.precursor_mz), adduct_ix=int(cchem.adduct_index(ad)),
                                   ce=float(cea6.mean()) if cea6.size else 0.0, ce_known=1.0 if cea6.size else 0.0,
                                   n_merged=1, mode=float(pol)))
            z1 = z2 = z3 = None
            if vecs2:
                pred = torch.sigmoid(s2_model(torch.tensor(np.stack(vecs2), device=dev)).mean(0)).cpu().numpy()
                pn = max(1e-8, float(np.linalg.norm(pred)))
                fps = [fp2215(s) for s in cands]
                raw = np.array([(float(f @ pred) / (float(np.linalg.norm(f)) * pn + 1e-8)) if f is not None else np.nan for f in fps], np.float64)
                z1 = _z(raw)
            if pms and items6:
                f10s = [f10(s) for s in cands]
                vix = [i for i, f in enumerate(f10s) if f is not None]
                if len(vix) >= 2:
                    F10 = torch.tensor(np.stack([f10s[i] for i in vix]), device=dev)
                    xv = v15m.encode_spec_v3_batch(
                        torch.tensor(np.stack(pms), device=dev), torch.tensor(np.stack(pis), device=dev),
                        torch.tensor(prs, device=dev, dtype=torch.float32), torch.tensor(ads, device=dev),
                        torch.tensor(mds, device=dev), torch.tensor(ces, device=dev, dtype=torch.float32),
                    )
                    _, _, sp_e = s2v3(xv)
                    cosv = (s2v3.encode_mol(F10) @ torch.nn.functional.normalize(sp_e.mean(0, keepdim=True), dim=-1)[0]).float().cpu().numpy()
                    zd, _ = bank_d.logits_el(items6)
                    rawd = (F10.cpu().numpy() @ zd.mean(0)).astype(np.float64)
                    full_c = np.full(len(cands), np.nan); full_d = np.full(len(cands), np.nan)
                    for j, vi in enumerate(vix):
                        full_c[vi] = cosv[j]; full_d[vi] = rawd[j]
                    z2 = _z(full_d); z3 = _z(full_c)
            zs = [z for z in (z1, z2, z3) if z is not None]
            if not zs:
                continue
            m = np.mean(np.stack(zs), 0)
            scored += 1
            if score_callback is not None:
                score_callback(mid, m)
            order = list(range(len(cands)))
            if mode == "promote":
                a = int(np.argmax(m))
                if (a != 0 and all(float(z[a]) > 0 for z in zs)
                        and float(m[a]) - float(m[0]) > thresh):
                    order = [a] + [j for j in order if j != a]
            elif mode == "promote_guard":
                a = int(np.argmax(m))
                if (a != 0 and all(float(z[a]) > 0 for z in zs)
                        and float(m[0]) < 0 and float(m[a]) - float(m[0]) > thresh):
                    order = [a] + [j for j in order if j != a]
            elif mode == "blanket":
                fixed = max(lock_k, int(mid in protected_leaders))
                order = blend_order(m, weight, fixed)
            if order != list(range(len(cands))):
                moved += 1
                changed_first += int(order[0] != 0)
                new[mid] = ";".join(cands[j] for j in order)

    out = sub.copy()
    out["smiles"] = [new[mid] for mid in sub["molecule_id"].astype(str)]
    sub.to_csv(work_p / "submission_before_guard.csv", index=False)
    tmp = work_p / "submission.guard.tmp.csv"
    out.to_csv(tmp, index=False)
    os.replace(tmp, sub_p)
    audit = {"status": "applied", "mode": mode, "thresh": thresh, "weight": weight, "device": dev,
             "scored_mols": scored, "changed_mols": moved, "changed_first": changed_first,
             "seconds": round(time.time() - t0, 2)}
    (work_p / "cons_guard_audit.json").write_text(json.dumps(audit, indent=2))
    return audit
