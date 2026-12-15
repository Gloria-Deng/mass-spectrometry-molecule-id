"""Spectrum-to-structure predictions on shortlists with the NP4 ensemble."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger


def standardize(values):
    v = np.asarray(values, dtype=np.float64)
    scale = np.std(v)
    return (v - v.mean()) / scale if scale > 1e-7 else np.zeros_like(v)


@torch.inference_mode()
def np4_scores(bundle, test, candidates, load_model, device):
    RDLogger.DisableLog("rdApp.*")
    model, features, config = load_model(bundle, "final_model.pt", device)
    bits = config["fp_bits"]
    cache, scores = {}, {}
    for mid, scans in test.groupby("molecule_id", sort=False):
        seq = candidates.get(str(mid), [])
        if len(seq) < 2:
            continue
        spec = []
        for row in scans.itertuples(index=False):
            x, n = features.peaks(row.ms2_mzs, row.ms2_normalized_intensities,
                                  row.precursor_mz, config["max_peaks"])
            if n >= config["min_peaks"]:
                meta, adduct = features.metadata(row.precursor_mz, row.adduct,
                                                row.ionization_mode, row.collision_energy_ev)
                spec.append((x, n, meta, adduct))
        if not spec:
            continue
        for s in seq:
            if s not in cache:
                cache[s] = features.structure(s, bits)[-1]
        fp = torch.as_tensor(np.stack([cache[s] for s in seq]), dtype=torch.float32, device=device)
        encoded = model.encode_molecules(fp)
        args = [torch.as_tensor(np.stack(col), device=device) for col in zip(*spec)]
        spec_emb, predicted = model.encode_spectra(*args)
        score = spec_emb @ encoded.T / config["temperature"]
        score += (predicted @ fp.T) * (config["fp_score_weight"] / bits)
        scores[str(mid)] = score.cpu().numpy()
        if len(scores) % 100 == 0:
            print("NP4 scored", len(scores), "molecules", flush=True)
    return scores


def read_candidates(file):
    frame = pd.read_csv(file, dtype=str, keep_default_na=False)
    return {row.molecule_id: [x for x in row.smiles.split(";") if x][:25]
            for row in frame.itertuples(index=False)}
