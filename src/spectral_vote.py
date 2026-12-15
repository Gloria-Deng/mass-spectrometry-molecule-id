"""Allow the same spectral consensus to decide all 25 positions in unshielded lists."""
from pathlib import Path

import numpy as np
import pandas as pd


def vote_order(signal):
    rank = np.arange(len(signal))
    return np.argsort(-(1.0 / (4.0 + rank) + 0.05 * np.asarray(signal)), kind="stable")


def apply_vote(root, votes):
    root = Path(root)
    path = root / "submission.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    changed, first = 0, 0
    rows = []
    for row in frame.itertuples(index=False):
        mid = row.molecule_id
        if mid not in votes:
            rows.append(row.smiles)
            continue
        candidates, signal = votes[mid]
        order = vote_order(signal)
        result = ";".join(candidates[i] for i in order)
        first += int(order[0] != 0)
        changed += int(result != row.smiles)
        rows.append(result)
    frame["smiles"] = rows
    frame.to_csv(path, index=False)
    return dict(scored=len(votes), changed=changed, first=first)
