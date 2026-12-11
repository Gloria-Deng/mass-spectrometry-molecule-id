from pathlib import Path

import pandas as pd


PANEL = Path.home() / "casmi_20261203"


def reciprocal_rank(candidates, answer):
    try:
        return 1 / (candidates[:25].index(answer) + 1)
    except ValueError:
        return 0.0


def same_formula_challenger(order, by_candidate, pair):
    incumbent = order.iloc[0]
    if incumbent.lib_max >= 0.90 or pd.isna(incumbent.formula):
        return None
    contenders = order.loc[order.formula.eq(incumbent.formula)].join(
        by_candidate[list(pair)], on="candidate_key")
    if len(contenders) < 2:
        return None
    winners = []
    for feature in pair:
        best = contenders.nlargest(2, feature)
        if len(best) < 2 or pd.isna(best[feature].iloc[1]) or best[feature].iloc[0] <= best[feature].iloc[1]:
            return None
        winners.append(best.candidate_key.iloc[0])
    challenger = winners[0]
    if challenger != incumbent.candidate_key and challenger == winners[1] and challenger in set(order.candidate_key.iloc[1:8]):
        return challenger
    return None


def main():
    catalog = pd.read_parquet(PANEL / "pubchem_candidates.parquet",
                              columns=["molecule", "scorer_key", "connectivity"])
    fingerprints = pd.read_parquet(PANEL / "panel_fpnet_scores.parquet",
                                   columns=["molecule", "ab_full", "fold0_full", "ab_partial", "fold0_partial"])
    if not catalog.molecule.equals(fingerprints.molecule):
        raise ValueError("Candidate and fingerprint rows differ")
    fingerprints["candidate_key"] = catalog.scorer_key.replace("", None).fillna(catalog.connectivity)
    initial = pd.read_parquet(PANEL / "main_candidates.parquet").sort_values("rank", kind="stable")
    useful = initial[["molecule", "candidate_key"]].drop_duplicates()
    fingerprints = fingerprints.merge(useful, on=["molecule", "candidate_key"], how="inner")
    fingerprints = fingerprints.groupby(["molecule", "candidate_key"], sort=False).max(numeric_only=True)
    methods = {"two_full_fingerprints": ("ab_full", "fold0_full"),
               "two_partial_fingerprints": ("ab_partial", "fold0_partial"),
               "full_and_partial_fold0": ("fold0_full", "fold0_partial")}
    records = []
    with_scores = set(fingerprints.index.get_level_values("molecule"))
    for (scenario, molecule), order in initial.groupby(["scenario", "molecule"], sort=False):
        answer = order.loc[order.is_truth, "candidate_key"]
        answer = answer.iloc[0] if len(answer) else None
        order_keys = order.candidate_key.tolist()
        before = reciprocal_rank(order_keys, answer)
        scores = fingerprints.loc[molecule] if molecule in with_scores else None
        for name, pair in methods.items():
            challenger = same_formula_challenger(order, scores, pair) if scores is not None else None
            after = before
            if challenger:
                updated = [challenger] + [key for key in order_keys if key != challenger]
                after = reciprocal_rank(updated, answer)
            records.append(dict(scenario=scenario, method=name, before=before, after=after,
                                changed=challenger is not None, improved=after > before, harmed=after < before))
    result = pd.DataFrame(records).groupby(["scenario", "method"], sort=False).agg(
        molecules=("before", "size"), before=("before", "mean"), after=("after", "mean"),
        changed=("changed", "sum"), improved=("improved", "sum"), harmed=("harmed", "sum")).reset_index()
    result["delta"] = result.after - result.before
    result.to_csv("fingerprint_agreement_comparison.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
