"""Unified 4-family orthogonal fusion engine (Contrastive 12 + Forward DAGs V14/V12/RRKM + DreaMSFP-D3 + PhysBreak/Subformula)."""
from pathlib import Path
import numpy as np
import pandas as pd


def _zscore(v):
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    out = np.zeros_like(v)
    if ok.sum() >= 2:
        s = float(np.std(v[ok]))
        if s > 1e-7:
            out[ok] = (v[ok] - float(np.mean(v[ok]))) / s
    return out


def _rrf(cols, weights, k=4.0):
    K = len(cols[0])
    acc = np.zeros(K, dtype=np.float64)
    wt = 0.0
    for c, w in zip(cols, weights):
        c = np.asarray(c, dtype=np.float64)
        ok = np.isfinite(c)
        if ok.sum() < 2 or float(np.std(c[ok])) < 1e-9:
            continue
        rks = np.full(K, (K + 1) / 2.0, dtype=np.float64)
        idx = np.flatnonzero(ok)
        for r, si in enumerate(np.argsort(-c[ok], kind="stable")):
            rks[idx[si]] = float(r)
        acc += w / (k + rks)
        wt += w
    return _zscore(acc / max(wt, 1e-9)) if wt > 0 else np.zeros(K, dtype=np.float64)


def _ortho_signals(seq, votes, fwd_map, drm_map, chem_map, fit_map, residual_fn, neg_flag=False, params=None):
    params = params or {}
    K = len(seq)
    orig_s, orig_z, orig_mat = votes
    om = {s: j for j, s in enumerate(orig_s)}
    z_tw = _zscore([orig_z[om[s]] if s in om else np.nan for s in seq]) if (orig_z is not None and len(orig_z) == len(orig_s)) else np.zeros(K)

    parts = []
    wts = []
    w_fwd = float(params.get("w_fwd", 0.42))
    w_drm = float(params.get("w_drm", 0.38))
    w_pb = float(params.get("w_pb", 0.20))
    w_sub = float(params.get("w_sub", 0.10))

    # Family 2: Forward MS/MS Fragmentation Physics (2-seed V14 + 3-seed V12 + RRKM)
    z_v14 = z_v12r = None
    if fwd_map:
        v14c = [fwd_map[s][0] if s in fwd_map else np.nan for s in seq]
        v14r = [fwd_map[s][1] if s in fwd_map else np.nan for s in seq]
        v14h = [fwd_map[s][2] if s in fwd_map else np.nan for s in seq]
        if np.isfinite(v14c).sum() >= 2:
            z_v14 = _zscore(0.55 * _zscore(v14c) + 0.35 * _zscore(v14r) + 0.10 * _zscore(v14h))
        v12c = [fwd_map[s][3] if s in fwd_map else np.nan for s in seq]
        rrkc = [fwd_map[s][4] if s in fwd_map else np.nan for s in seq]
        if np.isfinite(v12c).sum() >= 2:
            if np.isfinite(rrkc).sum() >= 2:
                z_v12r = _zscore(0.65 * _zscore(v12c) + 0.35 * _zscore(rrkc))
            else:
                z_v12r = _zscore(v12c)
    if z_v14 is not None and z_v12r is not None:
        z_fwd = _zscore(0.52 * z_v14 + 0.48 * z_v12r)
    elif z_v14 is not None:
        z_fwd = z_v14
    elif z_v12r is not None:
        z_fwd = z_v12r
    else:
        z_fwd = None
    if z_fwd is not None:
        parts.append(z_fwd)
        wts.append(w_fwd * (1.12 if neg_flag else 1.0))

    # Family 3: Pretrained DreaMSFP-D3-Full (10,226-bit FP)
    z_drm = None
    if drm_map:
        dbce = [drm_map[s][0] if s in drm_map else np.nan for s in seq]
        dtan = [drm_map[s][1] if s in drm_map else np.nan for s in seq]
        dcos = [drm_map[s][2] if s in drm_map else np.nan for s in seq]
        if np.isfinite(dbce).sum() >= 2:
            z_drm = _zscore(0.50 * _zscore(dbce) + 0.30 * _zscore(dtan) + 0.20 * _zscore(dcos))
            parts.append(z_drm)
            wts.append(w_drm * (1.10 if neg_flag else 1.0))

    # Family 4: PhysBreak v3 (SetTransformer + GBDT) + Elemental Subformula
    z_pb = None
    if chem_map:
        pbn = [chem_map[s][0] if s in chem_map else np.nan for s in seq]
        pbt = [chem_map[s][1] if s in chem_map else np.nan for s in seq]
        if np.isfinite(pbn).sum() >= 2:
            z_pb = _zscore(0.55 * _zscore(pbn) + 0.45 * _zscore(pbt))
            parts.append(z_pb)
            wts.append(w_pb)
    z_sub = _zscore([fit_map.get(s, np.nan) for s in seq]) if (fit_map and len(set(fit_map.values())) >= 2) else None
    if z_sub is not None:
        parts.append(z_sub)
        wts.append(w_sub)

    if parts:
        ws = np.array(wts, dtype=np.float64)
        ws /= ws.sum()
        z_lin = _zscore(sum(w * p for w, p in zip(ws, parts)))
        rrf_cols = list(parts) + ([z_tw] if np.std(z_tw) > 1e-6 else [])
        rrf_wts = list(ws) + ([0.25] if np.std(z_tw) > 1e-6 else [])
        z_rrf = _rrf(rrf_cols, rrf_wts, k=4.0)
        z_ortho = _zscore(0.75 * z_lin + 0.25 * z_rrf)
    else:
        z_ortho = np.zeros(K, dtype=np.float64)

    mass_err = np.array([residual_fn(s) for s in seq], dtype=np.float64)
    mass_pen = np.minimum(2.5, 0.5 * np.square(np.maximum(0.0, mass_err - 2.5) / 2.5))
    return dict(z_tw=z_tw, z_fwd=z_fwd, z_drm=z_drm, z_pb=z_pb, z_sub=z_sub,
                z_ortho=z_ortho, mass_err=mass_err, mass_pen=mass_pen)


def _same_formula_margin(scores, seq):
    K = len(seq)
    fms = [neutral_formula(s) for s in seq]
    m = np.zeros(K, dtype=np.float64)
    for k in range(K):
        if not fms[k]:
            continue
        peers = [j for j in range(K) if j != k and fms[j] == fms[k]]
        if peers:
            m[k] = np.clip(scores[k] - max(scores[j] for j in peers), -3.0, 3.0)
    return _zscore(m)


def _rerank_tail(seq, alpha, sinfo):
    if len(seq) < 3:
        return list(seq)
    idx = np.arange(len(seq), dtype=np.float64)
    sc = -np.log1p(idx) - sinfo["mass_pen"] + alpha * sinfo["z_ortho"]
    ord_j = [0] + [1 + j for j in np.argsort(-sc[1:], kind="stable")]
    return [seq[j] for j in ord_j]


def _dreams_boost_proposals(proposed, dprop_map):
    """Enrich P1 catalogue proposals with DreaMSFP-D3 scores when available."""
    if not proposed or not dprop_map:
        return proposed
    bces = [dprop_map[r["smiles"]][0] if r.get("smiles") in dprop_map else np.nan for r in proposed]
    tans = [dprop_map[r["smiles"]][1] if r.get("smiles") in dprop_map else np.nan for r in proposed]
    if np.isfinite(bces).sum() < 2:
        return proposed
    zd = _zscore(0.60 * _zscore(bces) + 0.40 * _zscore(tans))
    out = []
    for i, row in enumerate(proposed):
        r2 = dict(row)
        r2["dreams_z"] = float(zd[i])
        r2["hybrid"] = float(row.get("hybrid", 0.0)) + 0.55 * float(zd[i])
        out.append(r2)
    return sorted(out, key=lambda r: -float(r["hybrid"]))


def grand_finish_notebook(root, comp, assets, votes, proposals_by_id, variant, initial, references, params=None):
    params = params or {}
    output = Path(root) / "submission.csv"
    table = pd.read_csv(output, dtype=str, keep_default_na=False)
    full_test = pd.read_parquet(Path(comp) / "test.parquet")
    scans = {str(mid): list(zip(g.adduct, g.precursor_mz)) for mid, g in full_test.groupby("molecule_id")}
    groups = {str(mid): g for mid, g in full_test.groupby("molecule_id")}
    has_neg = {str(mid): any(str(a).endswith("-") for a in g.adduct) for mid, g in groups.items()}
    before = {r.molecule_id: r.smiles.split(";") for r in table.itertuples()}
    center = batch_center({m: a[0] for m, a in before.items()}, scans)

    # Active molecules (plus 12 processed preview molecules when in smoke preview so GPU code runs end-to-end!)
    supported = set(votes)
    if not supported and (Path(root) / "frozen_candidate_evidence.parquet").exists():
        ev = pd.read_parquet(Path(root) / "frozen_candidate_evidence.parquet", columns=["molecule_id", "processed"])
        supported.update(ev.loc[ev.processed, "molecule_id"].astype(str))

    # 1. DreaMSFP-D3-Full (fast GPU forward pass -> candidates + top-40 catalogue proposals)
    dreams_cands, dreams_props = score_dreams_fp(assets, comp, before, supported, proposals_by_id)
    # 2. Forward MS/MS Fragmentation Physics Ensemble (2-seed V14 + 3-seed V12 + RRKM)
    fwd_dags = score_forward_dags(assets, comp, before, supported, max_seconds=params.get("dag_max_s", 2400))
    # 3. PhysBreak v3 (5-fold SetTransformer + 5-fold GBDT)
    chemistry = cleavage_comparison(assets, comp, before, supported)
    print("Grand signals ready — DreaMS:", len(dreams_cands), "FwdDAG:", len(fwd_dags), "PhysBreak:", len(chemistry), flush=True)

    alpha = float(params.get("alpha", 0.25))
    b0 = float(params.get("b0", 1.20))
    beta = float(params.get("beta", 0.75))
    w_tw = float(params.get("w_tw", 0.35))
    boost_cat = bool(params.get("boost_cat", True))

    revised = {}
    for mid, values in votes.items():
        if mid not in scans or mid not in before or len(before[mid]) < 2:
            continue
        seq = before[mid]

        def residual(s):
            return abs(signed_error(scans[mid], uncharged_mass(s)) - center)

        proposed = proposals_by_id.get(mid, [])
        if boost_cat and mid in dreams_props:
            proposed = _dreams_boost_proposals(proposed, dreams_props[mid])

        if initial is not None and mid in initial:
            seq = reserve_order(seq, initial[mid], proposed, identity, residual)

        errors = mass_distances(seq, scans[mid], center)
        measured = references.get(mid, []) if references is not None else []
        fit = score_formulas(before[mid], groups[mid])
        neg_flag = has_neg.get(mid, False)

        if variant == "g1-lock1":
            # Ultra-safe Lock-1: fix only extreme mass errors (>=7ppm -> <=3ppm), protect Rank 1, rerank 2..25
            base = reference_order(mass_rank(seq, errors, keep=1, tolerance=2.0),
                                   measured, values, identity, residual, allow_first=False)
            sinfo = _ortho_signals(base, values, fwd_dags.get(mid, {}), dreams_cands.get(mid, {}),
                                   chemistry.get(mid, {}), fit, residual, neg_flag, params)
            result = _rerank_tail(base, alpha, sinfo)
        else:
            new_seq = calibrated_order(seq, errors)
            unchanged = new_seq[0]
            backed = supports_first(unchanged, measured, identity, residual)
            search = new_seq if backed else agreed_retrieval(new_seq, values, proposed, identity, residual, tail=False)
            comb = reference_order(search, measured, values, identity, residual, allow_first=(search[0] == unchanged))
            sinfo = _ortho_signals(comb, values, fwd_dags.get(mid, {}), dreams_cands.get(mid, {}),
                                   chemistry.get(mid, {}), fit, residual, neg_flag, params)

            if variant == "g2-posterior":
                if backed:
                    result = _rerank_tail(comb, max(alpha, 0.30), sinfo)
                else:
                    K = len(comb)
                    idx = np.arange(K, dtype=np.float64)
                    sf_w = float(params.get("sf_w", 0.0))
                    z_eff = _zscore(sinfo["z_ortho"] + sf_w * _same_formula_margin(sinfo["z_ortho"], comb)) if sf_w > 0 else sinfo["z_ortho"]
                    z_all = _zscore(w_tw * sinfo["z_tw"] + (1.0 - w_tw) * z_eff)
                    sc = -np.log1p(idx) - sinfo["mass_pen"] + beta * z_all
                    # Protect leader with calibrated log-odds bonus (optional gentle negative-mode relaxation)
                    neg_relax = float(params.get("neg_relax", 0.15 if params.get("neg_b0_relax", False) else 0.0))
                    sc[0] += (b0 - neg_relax) if neg_flag else b0
                    # Strict precursor mass & subformula guards for Rank-1 promotion
                    for j in range(1, K):
                        if sc[j] > sc[0]:
                            if sinfo["mass_err"][j] > 4.0:
                                sc[j] = sc[0] - 0.01
                            elif comb[j] in fit and comb[0] in fit and fit[comb[j]] < fit[comb[0]] - 0.12:
                                sc[j] = sc[0] - 0.01
                    ord_j = np.argsort(-sc, kind="stable")
                    result = [comb[j] for j in ord_j]
            elif variant == "g3-super-r1":
                tail_seq = _rerank_tail(comb, alpha, sinfo)
                if backed:
                    result = tail_seq
                else:
                    # Step A: F5 paired_leader corroborated by orthogonal physics+DreaMS
                    cand_f5 = paired_leader(tail_seq, values, fit, residual, chemistry.get(mid, {}))
                    if cand_f5[0] != tail_seq[0] and cand_f5[0] in comb:
                        j_p = comb.index(cand_f5[0])
                        result = cand_f5 if sinfo["z_ortho"][j_p] > sinfo["z_ortho"][0] - 0.05 else tail_seq
                    else:
                        result = tail_seq
                    # Step B: Unanimous multi-family super-consensus R1 if leader still unchanged
                    if result[0] == comb[0]:
                        s2 = _ortho_signals(result, values, fwd_dags.get(mid, {}), dreams_cands.get(mid, {}),
                                            chemistry.get(mid, {}), fit, residual, neg_flag)
                        voters = []
                        if np.std(s2["z_tw"]) > 1e-6:
                            voters.append(s2["z_tw"] - s2["z_tw"][0])
                        if s2["z_fwd"] is not None:
                            voters.append(s2["z_fwd"] - s2["z_fwd"][0])
                        if s2["z_drm"] is not None:
                            voters.append(s2["z_drm"] - s2["z_drm"][0])
                        if s2["z_pb"] is not None:
                            voters.append(s2["z_pb"] - s2["z_pb"][0])
                        if len(voters) >= 3:
                            V = np.stack(voters, axis=1)
                            min_d = V.min(axis=1)
                            mean_d = V.mean(axis=1) - np.log1p(np.arange(len(result)))
                            best_j = 0
                            best_sc = 0.0
                            for j in range(1, min(10, len(result))):
                                if s2["mass_err"][j] > 4.0:
                                    continue
                                if result[j] in fit and result[0] in fit and fit[result[j]] < fit[result[0]] - 0.10:
                                    continue
                                if min_d[j] >= 0.30 and mean_d[j] > 0.20 and mean_d[j] > best_sc:
                                    best_sc = mean_d[j]
                                    best_j = j
                            if best_j > 0:
                                result = list(result)
                                pick = result.pop(best_j)
                                result = [pick] + result
            else:
                result = _rerank_tail(comb, alpha, sinfo)

        revised[mid] = result[:25]

    table["smiles"] = [";".join(revised.get(m, before[m])) for m in table.molecule_id]
    table.to_csv(output, index=False)
    print(variant, "eligible", len(revised), "ppm", round(center, 3),
          "reordered", sum(before[m] != seq for m, seq in revised.items()),
          "changed first", sum(before[m][0] != seq[0] for m, seq in revised.items()), flush=True)
