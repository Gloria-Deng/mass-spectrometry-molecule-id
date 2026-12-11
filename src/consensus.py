from functools import lru_cache
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize


_consensus_tautomers = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=14000)
def candidate_identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    formula = rdMolDescriptors.CalcMolFormula(mol)
    Chem.RemoveStereochemistry(mol)
    key = Chem.MolToInchiKey(_consensus_tautomers.Canonicalize(mol))[:14]
    return key, formula


def consensus_index(choices, observations, same_formula=True):
    if len(choices) < 2:
        return 0
    leader, leader_formula = choices[0]
    head = observations.get(leader)
    if head is None or head.main_rank == 1 or head.library_max >= 0.90:
        return 0
    for index, (key, formula) in enumerate(choices[1:8], 1):
        entry = observations.get(key)
        if entry is None or entry.main_rank != 1 or entry.prefusion_rank != 1:
            continue
        if not same_formula or (leader_formula and formula == leader_formula):
            return index
    return 0


def move_to_first(choices, index):
    return [choices[index], *choices[:index], *choices[index + 1:]] if index else choices


def apply_source_agreement(directory):
    work = Path(directory)
    signals = pd.read_parquet(work / "frozen_candidate_evidence.parquet",
                              columns=["molecule_id", "metric_key", "main_rank", "prefusion_rank",
                                       "library_max", "processed"])
    by_molecule = {}
    for row in signals.loc[signals.processed].itertuples(index=False):
        by_molecule.setdefault(str(row.molecule_id), {})[row.metric_key] = row

    submission = work / "submission.csv"
    frame = pd.read_csv(submission, dtype=str, keep_default_na=False)
    orders, changed = [], 0
    for entry in frame.itertuples(index=False):
        candidates = entry.smiles.split(";")
        available = by_molecule.get(entry.molecule_id)
        if available and len(candidates) > 1:
            index = consensus_index([candidate_identity(s) for s in candidates[:8]], available)
            candidates = move_to_first(candidates, index)
            changed += int(index > 0)
        orders.append(";".join(candidates))
    if changed:
        pending = work / "submission.source_agreement.csv"
        frame.assign(smiles=orders).to_csv(pending, index=False)
        pending.replace(submission)
    print(f"[source agreement] {changed} first candidates updated across {len(frame)} lists", flush=True)


if __name__ == "__main__":
    apply_source_agreement("/kaggle/working")
