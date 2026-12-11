"""Memory-lean doc-adaptive ranking test on the fold-safe PubChem panel."""
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE = "."


def main():
    pc = pq.read_table(os.path.join(BASE, "pubchem_candidates.parquet"),
                       columns=["molecule", "tier_row", "connectivity", "is_truth",
                                "log_substances", "log_pubmed", "log_patents"]).to_pandas()
    fs = pq.read_table(os.path.join(BASE, "panel_fpnet_scores.parquet"),
                       columns=["tier_row", "fold0_full"]).to_pandas()
    fs = fs.groupby("tier_row", as_index=False)["fold0_full"].max()
    df = pc.merge(fs, on="tier_row", how="left", validate="many_to_one")
    del pc, fs
    df["doc"] = (df["log_substances"].to_numpy(np.float32)
                 + df["log_pubmed"].to_numpy(np.float32)
                 + df["log_patents"].to_numpy(np.float32))
    df = df.dropna(subset=["fold0_full"])
    df["mol_code"] = pd.factorize(df["molecule"], sort=False)[0]
    df["key_code"] = pd.factorize(df["connectivity"], sort=False)[0]
    df = df.sort_values(["mol_code", "tier_row"], kind="stable").reset_index(drop=True)
    print("rows", len(df), "molecules", df.mol_code.nunique())

    cols = {c: df[c].to_numpy() for c in ["mol_code", "key_code", "fold0_full", "doc", "is_truth"]}
    bounds = np.flatnonzero(np.diff(cols["mol_code"])) + 1
    starts = np.r_[0, bounds]
    ends = np.r_[bounds, len(df)]

    truth = {}
    orders = {}
    stats = {}
    for s, e in zip(starts, ends):
        mol = int(cols["mol_code"][s])
        k = cols["key_code"][s:e]
        f = cols["fold0_full"][s:e].astype(np.float64)
        d = cols["doc"][s:e].astype(np.float64)
        t = cols["is_truth"][s:e]
        # collapse duplicate keys by max
        uk, inv = np.unique(k, return_inverse=True)
        fmax = np.full(len(uk), -1e18)
        dmax = np.full(len(uk), -1e18)
        tmax = np.zeros(len(uk), bool)
        np.maximum.at(fmax, inv, f)
        np.maximum.at(dmax, inv, d)
        np.logical_or.at(tmax, inv, t)
        zf = (fmax - fmax.mean()) / (fmax.std() if fmax.std() > 1e-9 else 1.0)
        zd = (dmax - dmax.mean()) / (dmax.std() if dmax.std() > 1e-9 else 1.0)
        doc_order = np.argsort(-zd, kind="stable")
        margin = float(zd[doc_order[0]] - zd[doc_order[1]]) if len(uk) > 1 else 99.0
        blend = 0.65 * zf + 0.35 * zd
        blend_order = np.argsort(-blend, kind="stable")
        orders[mol] = (uk[doc_order], uk[blend_order])
        ti = np.flatnonzero(tmax)
        truth[mol] = uk[ti[0]] if ti.size else None
        stats[mol] = (margin, float(dmax[tmax].max()) if tmax.any() else 0.0)

    def score(pick):
        vals = []
        for mol, (dord, bord) in orders.items():
            keys = dord if pick(mol) else bord
            t = truth[mol]
            rr = 0.0
            for i, kk in enumerate(keys[:25]):
                if kk == t:
                    rr = 1.0 / (i + 1)
                    break
            vals.append(rr)
        return float(np.mean(vals))

    print("doc   :", round(score(lambda m: True), 4))
    print("blend :", round(score(lambda m: False), 4))
    for tau in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        n = sum(1 for m in orders if stats[m][0] >= tau)
        print(f"adaptive margin>={tau}: {score(lambda m, t=tau: stats[m][0] >= t):.4f} (doc {n}/250)")
    for thr in [20, 22, 24, 26]:
        print(f"adaptive margin>=0.75 & truthdoc>={thr}: "
              f"{score(lambda m, t=thr: stats[m][0] >= 0.75 and stats[m][1] >= t):.4f}")


if __name__ == "__main__":
    main()
