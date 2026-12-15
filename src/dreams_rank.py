"""Score candidates and optional catalogue proposals with pretrained DreaMSFP-D3-Full (10,226-bit FP)."""
import pathlib
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def score_dreams_fp(assets, comp, before, active_ids, proposals_by_id=None, max_seconds=600):
    t0 = time.monotonic()
    pathlib.WindowsPath = pathlib.PosixPath
    ckpt = next(Path(assets).rglob("dreamsfp_d3_full_s1.pt"), None)
    fp_bits_path = next(Path(assets).rglob("casmi26-v2-pool/fp_bits.npy"), None)
    fpnet6_path = next(Path(assets).rglob("casmi26-v4b-models/code/casmi/fpnet6.py"), None)
    if ckpt is None or fp_bits_path is None or fpnet6_path is None:
        print("DreaMSFP assets missing:", ckpt, fp_bits_path, fpnet6_path, flush=True)
        return {}, {}

    code_root = str(fpnet6_path.parent.parent)
    for mod in list(sys.modules):
        if mod == "casmi" or mod.startswith("casmi."):
            del sys.modules[mod]
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    from casmi import chem, fpnet6

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp_bits = np.load(fp_bits_path)
    bank = fpnet6.ModelBank([str(ckpt)], device=device)
    print("Loaded DreaMSFP-D3 on", device, bank.describe(), flush=True)

    target_ids = set(active_ids)
    if not target_ids:
        return {}, {}

    # Collect unique SMILES across candidates (and top-40 retrieval proposals if provided)
    uniq_s = set()
    for m in target_ids:
        for s in before.get(m, []):
            if s:
                uniq_s.add(s)
        if proposals_by_id and m in proposals_by_id:
            for row in proposals_by_id[m][:40]:
                s = row.get("smiles")
                if s:
                    uniq_s.add(s)
    fp_map = {}
    for s in uniq_s:
        raw = chem.raw_fingerprint(s)
        if raw is not None:
            fp_map[s] = raw[fp_bits].astype(np.float32)

    table = pd.read_parquet(Path(comp) / "test.parquet")
    items = []
    mol_spans = {}
    for mid, g in table.groupby("molecule_id", sort=False):
        mid = str(mid)
        if mid not in target_ids:
            continue
        start = len(items)
        for r in g.itertuples(index=False):
            mz, it = fpnet6.prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            adduct = str(r.adduct)
            ce_raw = getattr(r, "collision_energy_ev", None)
            ce_arr = np.asarray(ce_raw if ce_raw is not None else [], dtype=float).reshape(-1)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            ce = float(ce_arr.mean()) if len(ce_arr) else 0.0
            ce_known = 1.0 if len(ce_arr) else 0.0
            n_merged = float(max(1, len(ce_arr)))
            mode = -1.0 if adduct.endswith("-") or str(getattr(r, "ionization_mode", "POSITIVE")).upper().startswith("N") else 1.0
            items.append(dict(
                mz=mz, it=it, prec=float(r.precursor_mz), adduct_ix=chem.adduct_index(adduct),
                ce=ce, ce_known=ce_known, n_merged=n_merged, mode=mode,
            ))
        mol_spans[mid] = (start, len(items))

    if not items:
        return {}, {}

    logits, _ = bank.logits_el(items, bs=64)
    zt = torch.from_numpy(logits)
    lp1 = F.logsigmoid(zt).numpy()
    lp0 = F.logsigmoid(-zt).numpy()
    prob = torch.sigmoid(zt).numpy()

    def _score_smiles_list(seq, a, b):
        valid = [s for s in seq if s in fp_map]
        if not valid:
            return {}
        Y = np.stack([fp_map[s] for s in valid], axis=0)
        m_lp1 = lp1[a:b].mean(axis=0)
        m_lp0 = lp0[a:b].mean(axis=0)
        m_p = prob[a:b].mean(axis=0)
        bce = (Y @ m_lp1) + ((1.0 - Y) @ m_lp0)
        dot = Y @ m_p
        ysum = Y.sum(axis=1)
        psum = float(m_p.sum())
        tan = dot / np.maximum(ysum + psum - dot, 1e-6)
        cos = dot / np.maximum(np.sqrt(ysum) * np.linalg.norm(m_p), 1e-6)
        return {s: (float(bce[i]), float(tan[i]), float(cos[i])) for i, s in enumerate(valid)}

    cand_scores = {}
    prop_scores = {}
    for mid, (a, b) in mol_spans.items():
        if a >= b:
            continue
        cand_scores[mid] = _score_smiles_list(before.get(mid, []), a, b)
        if proposals_by_id and mid in proposals_by_id:
            psmis = [row["smiles"] for row in proposals_by_id[mid][:40] if row.get("smiles")]
            prop_scores[mid] = _score_smiles_list(psmis, a, b)

    del bank
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"DreaMSFP-D3 scored {len(cand_scores)} molecules ({len(items)} spectra, {len(fp_map)} FPs) in {time.monotonic()-t0:.1f}s", flush=True)
    return cand_scores, prop_scores
