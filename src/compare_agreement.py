from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

from consensus import candidate_identity, consensus_index, move_to_first


def rr(rows):
    return next((1.0 / index for index, row in enumerate(rows, 1) if row.label), 0.0)


def main():
    RDLogger.DisableLog("rdApp.*")
    table = pd.read_parquet(Path("labelled_candidate_scores.parquet"))
    table = table.sort_values("baseline_rank", kind="stable")
    report = []
    for molecule_id, frame in table.groupby("molecule_id", sort=False):
        variants = list(frame.itertuples(index=False))
        evidence = {row.metric_key: row for row in variants if row.processed}
        identities = [(row.metric_key, candidate_identity(row.smiles)[1]) for row in variants[:8]]
        before = rr(variants)
        for method, restricted in (("same_formula", True), ("all_formulas", False)):
            choice = consensus_index(identities, evidence, same_formula=restricted)
            after = rr(move_to_first(variants, choice))
            report.append((molecule_id, variants[0].role, method, bool(choice), before, after))
    rows = pd.DataFrame(report, columns=["molecule", "split", "method", "changed", "before", "after"])
    rows["difference"] = rows.after - rows.before
    output = []
    for (split, method), group in rows.groupby(["split", "method"], sort=False):
        delta = group.difference.to_numpy()
        rng = np.random.default_rng(20261204)
        sample = delta[rng.integers(len(delta), size=(4000, len(delta)))].mean(axis=1)
        low, high = np.quantile(sample, [0.025, 0.975])
        output.append(dict(split=split, method=method, molecules=len(group),
                           original=group.before.mean(), modified=group.after.mean(), delta=delta.mean(),
                           low95=low, high95=high, changed=int(group.changed.sum()),
                           improved=int((delta > 0).sum()), harmed=int((delta < 0).sum())))
    summary = pd.DataFrame(output)
    summary.to_csv("source_agreement_formula.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
