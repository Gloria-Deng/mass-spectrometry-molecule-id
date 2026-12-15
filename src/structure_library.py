"""Retrieve candidates from public structure tables without access to reference spectra."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize


def structure_catalogue(pool_file, extra_file):
    main = pd.read_parquet(pool_file, columns=["mass", "smiles", "key"])
    extra = pd.read_parquet(extra_file, columns=["exact_mass", "smiles", "ik14"])
    extra = extra.rename(columns={"exact_mass": "mass", "ik14": "key"})
    joined = pd.concat([main, extra.loc[extra.smiles.notna()].drop_duplicates("key")], ignore_index=True)
    return joined.drop_duplicates("key").sort_values("mass").reset_index(drop=True)


@lru_cache(maxsize=24000)
def identity(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
    return Chem.MolToInchiKey(m)[:14]


def standardize_column(v, floor):
    return (v - np.mean(v)) / max(floor, np.std(v, ddof=1) if len(v) > 1 else 0.)


@torch.inference_mode()
def model_ratings(kit, scans, fp, device):
    net, features, cfg = kit
    records = []
    for r in scans.itertuples(index=False):
        peaks, count = features.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, cfg["max_peaks"])
        meta, adduct = features.metadata(r.precursor_mz, r.adduct, r.ionization_mode, r.collision_energy_ev)
        records.append((peaks, count, meta, adduct))
    args = [torch.as_tensor(np.stack(x), device=device) for x in zip(*records)]
    z, pred = net.encode_spectra(*args)
    encoded = net.encode_molecules(fp)
    sim = z @ encoded.T / cfg["temperature"]
    sim += (pred @ fp.T) * (cfg["fp_score_weight"] / cfg["fp_bits"])
    return standardize_column(sim.mean(0).cpu().numpy(), .01)


def proposals(scans, catalogue, models, device, neutral_mass, spectrum_groups, match_score):
    target = np.nanmedian(neutral_mass(scans.precursor_mz, scans.adduct))
    lo, hi = np.searchsorted(catalogue.mass.to_numpy(), target * np.array([1 - 15e-6, 1 + 15e-6]))
    table = catalogue.iloc[lo:hi].copy()
    if not len(table):
        return []
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = table.smiles.map(Chem.MolFromSmiles)
    table = table.loc[mols.notna()].copy()
    if table.empty:
        return []
    fps = np.stack([gen.GetFingerprintAsNumPy(m) for m in mols.dropna()])
    fp = torch.as_tensor(fps, device=device, dtype=torch.float32)
    groups = spectrum_groups(scans)
    fragments = np.asarray([match_score(s, groups) for s in table.smiles])
    table["fragments_z"] = standardize_column(fragments, .06)
    for name, kit in models.items():
        table[name + "_z"] = model_ratings(kit, scans, fp, device)
    error = (target / table.mass - 1) * 1e6
    center = 1.5 if "instrument_type" in scans and scans.instrument_type.iloc[0] == "timsTOF" else 0.
    fit = np.exp(-.5 * ((error - center) / 2.5) ** 2)
    table["hybrid"] = .5 * (table.x1_z + table.np4_z + table.fragments_z + fit)
    return table.sort_values("hybrid", ascending=False, kind="stable").head(25).to_dict("records")


def retrieve_additions(candidates, spectra, catalogue, models, device, neutral_mass,
                       spectrum_groups, match_score, extend_list, slots):
    RDLogger.DisableLog("rdApp.*")
    output = {}
    for mid, scans in spectra.groupby("molecule_id", sort=False):
        mid = str(mid)
        if mid not in candidates:
            continue
        ranked = proposals(scans, catalogue, models, device, neutral_mass, spectrum_groups, match_score)
        before = candidates[mid]
        if len(before) < 25:
            seen = {identity(s) for s in before}
            seq = before.copy()
            for row in ranked:
                key = identity(row["smiles"])
                if key and key not in seen:
                    seq.append(row["smiles"])
                    seen.add(key)
                if len(seq) == 25:
                    break
            output[mid] = seq
        else:
            output[mid] = extend_list(before, ranked, identity, slots)
        if len(output) % 50 == 0:
            print("Expanded catalogue", len(output), flush=True)
    return output
