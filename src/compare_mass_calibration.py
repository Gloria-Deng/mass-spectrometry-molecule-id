import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors


ADDUCTS = {"[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218,
           "[M+NH4]+": 18.033823, "[M+K]+": 38.963158, "[M+Cl]-": 34.969402}


def exact_mass(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    return Descriptors.ExactMolWt(molecule) if molecule is not None else np.nan


def evaluate(data, name, predictors):
    table = []
    for method, corrected in predictors.items():
        error = 1e6 * (corrected - data.exact) / data.exact
        medians = data.assign(ppm=error).groupby("inchikey14", sort=False).ppm.median()
        table.append(dict(cohort=name, method=method, molecules=len(medians),
                          median_abs_ppm=medians.abs().median(), mean_abs_ppm=medians.abs().mean(),
                          within_3ppm=medians.abs().le(3).mean(),
                          within_existing_window=medians.between(-3.0, 4.6).mean()))
    return table


def compare_windows(group, adduct, pool):
    columns = group.assign(calibrated=group.neutral / (1 + adduct * 1e-6))
    query = columns.groupby("inchikey14", sort=False).agg(
        original=("neutral", "median"), calibrated=("calibrated", "median"), exact=("exact", "first"))
    catalog = np.sort(pd.read_parquet(pool, columns=["mass"]).mass.to_numpy())
    out = []
    for name, method in (("existing", "original"), ("calibrated", "calibrated"), ("union", "original")):
        target = query[method].to_numpy()
        low, high = target / (1 + 4.6e-6), target / (1 - 3.0e-6)
        if name == "union":
            calibrated = query.calibrated.to_numpy()
            low = np.minimum(low, calibrated / (1 + 3.0e-6))
            high = np.maximum(high, calibrated / (1 - 3.0e-6))
        reachable = query.exact.between(low, high)
        size = np.searchsorted(catalog, high, side="right") - np.searchsorted(catalog, low)
        out.append(dict(method=name, molecules=len(query), reachable=int(reachable.sum()),
                        median_candidates=float(np.median(size)), mean_candidates=float(np.mean(size))))
    summary = pd.DataFrame(out)
    summary.to_csv("mass_window_comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--pool", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    columns = ["ingest_lib", "inchikey14", "normalized_smiles", "ionization_mode",
               "adduct", "instrument_type", "precursor_mz"]
    table = pq.read_table(args.train, columns=columns).to_pandas()
    data = table.loc[table.ingest_lib.isin(["enveda-180", "enveda-np-examples"])
                     & table.adduct.isin(ADDUCTS) & table.instrument_type.eq("timsTOF")].copy()
    del table
    data = data.dropna(subset=["precursor_mz", "inchikey14", "normalized_smiles"])
    data["neutral"] = data.precursor_mz - data.adduct.map(ADDUCTS)
    combined = data.groupby(["ingest_lib", "inchikey14", "ionization_mode", "adduct"], sort=False).agg(
        neutral=("neutral", "median"), smiles=("normalized_smiles", "first"), spectra=("neutral", "size")
    ).reset_index()
    naturally = combined.loc[combined.ingest_lib.eq("enveda-np-examples")]
    reference = combined.loc[combined.ingest_lib.eq("enveda-180") & ~combined.inchikey14.isin(naturally.inchikey14)]
    identities = reference.inchikey14.drop_duplicates().sample(n=min(60000, reference.inchikey14.nunique()),
                                                               random_state=20261204).tolist()
    split = int(0.8 * len(identities))
    fit_keys, holdout_keys = set(identities[:split]), set(identities[split:])
    selected = pd.concat([naturally, reference.loc[reference.inchikey14.isin(identities)]], ignore_index=True)
    structures = selected.smiles.drop_duplicates().tolist()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        exact = dict(zip(structures, pool.map(exact_mass, structures, chunksize=256)))
    selected["exact"] = selected.smiles.map(exact)
    selected = selected.loc[selected.exact.gt(40)].copy()
    selected["ppm"] = 1e6 * (selected.neutral - selected.exact) / selected.exact
    training = selected.loc[selected.inchikey14.isin(fit_keys) & selected.ppm.abs().lt(25)]
    by_mode = training.groupby("ionization_mode").ppm.median()
    by_adduct = training.groupby("adduct").ppm.median()
    counts = training.groupby("adduct").inchikey14.nunique()
    by_adduct = by_adduct.loc[counts.ge(100)]
    print(f"Calibration on {training.inchikey14.nunique():,} independent Enveda-180 identities", flush=True)
    print(by_adduct.to_string(), flush=True)
    details = []
    for name, group in (("heldout_enveda180", selected.loc[selected.inchikey14.isin(holdout_keys)]),
                        ("natural_products", selected.loc[selected.ingest_lib.eq("enveda-np-examples")])):
        if group.empty:
            continue
        mode = group.ionization_mode.map(by_mode).fillna(0)
        adduct = group.adduct.map(by_adduct).fillna(mode)
        details.extend(evaluate(group, name, {"original": group.neutral,
                                               "ion_mode": group.neutral / (1 + mode * 1e-6),
                                               "adduct": group.neutral / (1 + adduct * 1e-6)}))
        if name == "natural_products" and args.pool:
            compare_windows(group, adduct, args.pool)
    summary = pd.DataFrame(details)
    summary.to_csv("mass_calibration_comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
