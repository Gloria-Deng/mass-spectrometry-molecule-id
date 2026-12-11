"""Fair (fold-safe) evaluation of PubChem-channel candidate ranking on the 250 NP panel.

Reads the candidate tables built on 2026-12-03 and reports MRR@25 for
individual scores, documentation priors and blends, overall and per scenario.
"""
import json
import os

import numpy as np
import pandas as pd

BASE = "."


def mrr_at_25(df, score_col, group="molecule", top=25):
    out = []
    for mol, g in df.groupby(group, sort=False):
        g = g.sort_values(score_col, ascending=False, kind="stable")
        if top is not None:
            g = g.head(top)
        hit = np.flatnonzero(g["is_truth"].to_numpy())
        out.append((mol, 1.0 / (hit[0] + 1) if hit.size else 0.0))
    s = pd.Series({m: v for m, v in out})
    return s


def zscore(s):
    s = s.astype("float64")
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd if sd > 1e-9 else 1.0)


def main():
    pc = pd.read_parquet(os.path.join(BASE, "pubchem_candidates.parquet"))
    fs = pd.read_parquet(os.path.join(BASE, "panel_fpnet_scores.parquet"))
    df = pc.merge(fs, on=["molecule", "tier_row"], how="left", validate="one_to_one")
    df["doc"] = df[["log_substances", "log_pubmed", "log_patents"]].sum(axis=1)
    print("rows", len(df), "molecules", df["molecule"].nunique())

    # truth presence inside the candidate window
    cov = df.groupby("molecule")["is_truth"].any()
    print("truth present in window:", int(cov.sum()), "/", len(cov))

    scores = ["partial_score", "fpnet_score", "fold0_full", "ab_full", "fold0_partial", "ab_partial"]
    res = {}
    for col in scores:
        sub = df.dropna(subset=[col])
        res[col] = mrr_at_25(sub, col)
        print(f"{col:14s} MRR@25={res[col].mean():.5f} n={len(res[col])}")

    # blends: z(score) + w * z(doc)
    for col in ["fold0_full", "ab_full", "fpnet_score", "fold0_partial"]:
        sub = df.dropna(subset=[col]).copy()
        sub["_z"] = sub.groupby("molecule")[col].transform(zscore)
        sub["_zd"] = sub.groupby("molecule")["doc"].transform(zscore)
        for w in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
            sub["_s"] = sub["_z"] + w * sub["_zd"]
            r = mrr_at_25(sub, "_s")
            print(f"z({col})+{w:.2f}*doc MRR@25={r.mean():.5f}")
            res[f"z_{col}_doc{w}"] = r

    # blend two model families
    for a, b in [("fold0_full", "ab_partial"), ("fold0_full", "fpnet_score")]:
        sub = df.dropna(subset=[a, b]).copy()
        za = sub.groupby("molecule")[a].transform(zscore)
        zb = sub.groupby("molecule")[b].transform(zscore)
        for w in [0.25, 0.5, 0.75]:
            sub["_s"] = za + w * zb
            r = mrr_at_25(sub, "_s")
            print(f"z({a})+{w}*z({b}) MRR@25={r.mean():.5f}")
            res[f"z_{a}_{w}_{b}"] = r

    # best single oracle over all scores (upper bound on reranking existing window)
    sub = df.dropna(subset=["fold0_full", "fpnet_score"]).copy()
    z1 = sub.groupby("molecule")["fold0_full"].transform(zscore)
    z2 = sub.groupby("molecule")["fpnet_score"].transform(zscore)
    zd = sub.groupby("molecule")["doc"].transform(zscore)
    sub["_m"] = np.maximum.reduce([z1, z2, zd])
    print("max(z_fold0,z_fpnet,z_doc) MRR@25=", mrr_at_25(sub, "_m").mean())

    # per-scenario evaluation using main_candidates ranks as reference systems
    mc = pd.read_parquet(os.path.join(BASE, "main_candidates.parquet"))
    mc = mc[mc["rank"] <= 25]
    for scen, g in mc.groupby("scenario"):
        mrr = g.groupby("molecule")["is_truth"].apply(lambda s: 1.0 / (np.flatnonzero(s.to_numpy())[0] + 1) if s.any() else 0.0)
        print(f"pipeline[{scen}] MRR@25={mrr.mean():.5f} molecules={len(mrr)}")

    out = {k: float(v.mean()) for k, v in res.items()}
    with open(os.path.join(BASE, "fold0_bench_1205.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
