"""Stratified fold-safe analysis: where does documentation carry the ranking, and where is the model needed?"""
import os

import numpy as np
import pandas as pd

BASE = "."


def zscore(s):
    s = s.astype("float64")
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd if sd > 1e-9 else 1.0)


def mrr(df, col, top=25):
    vals = {}
    for mol, g in df.groupby("molecule", sort=False):
        g = g.sort_values(col, ascending=False, kind="stable").head(top)
        hit = np.flatnonzero(g["is_truth"].to_numpy())
        vals[mol] = 1.0 / (hit[0] + 1) if hit.size else 0.0
    return pd.Series(vals)


def main():
    pc = pd.read_parquet(os.path.join(BASE, "pubchem_candidates.parquet"),
                         columns=["molecule", "tier_row", "fpnet_score", "is_truth",
                                  "log_substances", "log_pubmed", "log_patents", "in_pool", "np_flags"])
    fs = pd.read_parquet(os.path.join(BASE, "panel_fpnet_scores.parquet"),
                         columns=["molecule", "tier_row", "fold0_full", "ab_full"])
    df = pc.merge(fs, on=["molecule", "tier_row"], how="left")
    df["doc"] = df[["log_substances", "log_pubmed", "log_patents"]].sum(axis=1)
    df = df.dropna(subset=["fold0_full"])

    rows = []
    for mol, g in df.groupby("molecule", sort=False):
        truth = g[g.is_truth]
        if truth.empty:
            continue
        tdoc = float(truth["doc"].max())
        # rank of truth by doc
        order = g.sort_values("doc", ascending=False, kind="stable").head(25)
        hit = np.flatnonzero(order["is_truth"].to_numpy())
        doc_rank = hit[0] + 1 if hit.size else 99
        rows.append(dict(molecule=mol, truth_doc=tdoc, doc_rank=doc_rank,
                         n_cand=len(g), max_doc=float(g["doc"].max())))
    meta = pd.DataFrame(rows).set_index("molecule")
    meta["doc_q"] = pd.qcut(meta["truth_doc"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])

    df = df.set_index("molecule")
    df["z_fold0"] = df.groupby(level=0)["fold0_full"].transform(zscore)
    df["z_doc"] = df.groupby(level=0)["doc"].transform(zscore)
    df["bladder"] = df["z_fold0"] + 0.35 * df["z_doc"]
    for col in ["fold0_full", "doc", "bladder"]:
        s = mrr(df.reset_index(), col)
        meta[f"mrr_{col}"] = s.reindex(meta.index)

    print(meta.groupby("doc_q", observed=True)[["truth_doc", "doc_rank", "n_cand", "mrr_fold0_full", "mrr_doc", "mrr_bladder"]].mean().round(4).to_string())
    print("\noverall doc rank1 share:", float((meta.doc_rank == 1).mean()).__round__(4))
    print("overall doc top5 share:", float((meta.doc_rank <= 5).mean()).__round__(4))
    print("overall mrr fold0:", round(float(meta.mrr_fold0_full.mean()), 4),
          "doc:", round(float(meta.mrr_doc.mean()), 4),
          "blend:", round(float(meta.mrr_bladder.mean()), 4))


if __name__ == "__main__":
    main()
