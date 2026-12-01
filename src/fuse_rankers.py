"""hpxg CPU: does our lambdarank head gain anything from a second, decorrelated member?

Round-8 follow-up to casmi_r7_ranker.py. Round 7 measured lambdarank > the baseline 4-booster configuration
(+0.016 MRR@25, paired t=3.47, 9/10 folds) and logreg much weaker (-0.033) but structurally
different. On every other board we have played, a weak-but-decorrelated member only earns its slot
when the blend is measured on the SAME out-of-fold rows, so that is what this file does before any
submission slot gets spent on a fusion.

Ruler is unchanged and is a COMPONENT ruler: GroupKFold over the 819 molecule groups, MRR@25 inside
held-out groups, i.e. the competition's own metric applied to this one stage. A gain here licenses one
rerun; it does not predict a leaderboard score.

Three instrument controls, because this is the kind of file that can quietly score nothing:
  IDENTITY  blending an arm with itself must reproduce that arm bit-for-bit (0 differing rank-1 picks,
            max abs diff 0.0). If that fails the fusion code is wrong, not the science.
  DENOM     every arm prints groups_scored / groups_nopos and any mismatch with the full set is a
            named failure, not a better-looking number.
  SHAM      a random-score arm must score near the constant-arm reference; if a random arm beats a
            real one the fold bookkeeping is broken.

    outputs casmi_r8_fuse.py
"""
import hashlib
import json
import os
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import lightgbm as lgb

NPZ = os.environ.get("RT_NPZ", "outputs")
OUT = os.environ.get("RT_OUT", "outputs")
OOFS = os.environ.get("RT_OOFS", "outputs")
N_SPLITS = int(os.environ.get("RT_SPLITS", "10"))
K = 25
THREADS = int(os.environ.get("RT_THREADS", "4"))


def mrr_at_k(scores, labels, k=K):
    order = np.argsort(-scores, kind="stable")
    lab = np.asarray(labels)[order]
    pos = np.flatnonzero(lab > 0)
    if pos.size == 0:
        return None, None
    r = int(pos[0]) + 1
    return (1.0 / r if r <= k else 0.0), (1.0 if r <= k else 0.0)


def eval_groups(pred, y, g):
    rr, hit, ns, nopos, top1 = [], [], 0, 0, []
    for gi in np.unique(g):
        m = g == gi
        v, h = mrr_at_k(pred[m], y[m])
        if v is None:
            nopos += 1
            continue
        rr.append(v)
        hit.append(h)
        ns += 1
        top1.append(int(np.argmax(-pred[m])))
    return (float(np.mean(rr)) if rr else 0.0, float(np.mean(hit)) if hit else 0.0, ns, nopos,
            np.array(top1, dtype=np.int64) if top1 else np.zeros(0, dtype=np.int64))


def base_params():
    return dict(objective="binary", n_estimators=400, learning_rate=0.05, num_leaves=63,
                min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=5.0, n_jobs=THREADS, verbosity=-1)


def _lambdarank(Xtr, ytr, gtr, Xte):
    o = np.argsort(gtr, kind="stable")
    X, y, g = Xtr[o], ytr[o], gtr[o]
    q = np.bincount(np.unique(g, return_inverse=True)[1])
    p = base_params()
    p.update(objective="lambdarank", label_gain=[0, 1], random_state=5, n_estimators=300)
    m = lgb.LGBMRanker(**p)
    m.fit(X, y, group=q)
    return m.predict(Xte)


def _logreg(Xtr, ytr, gtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    m = LogisticRegression(max_iter=3000, C=0.3, n_jobs=THREADS)
    m.fit((Xtr - mu) / sd, ytr)
    return m.decision_function((Xte - mu) / sd)


def _lgbm(n_seeds, over=None):
    def f(Xtr, ytr, gtr, Xte):
        ps = []
        for s in range(n_seeds):
            p = base_params()
            p.update(random_state=1000 + s, bagging_seed=7 + s, feature_fraction_seed=11 + s)
            if over:
                p.update(over)
            m = lgb.LGBMClassifier(**p)
            m.fit(Xtr, ytr)
            ps.append(m.predict_proba(Xte)[:, 1])
        return np.mean(ps, axis=0)
    return f


def _random(Xtr, ytr, gtr, Xte):
    rng = np.random.default_rng(7)
    return rng.standard_normal(len(Xte))


def arms():
    return {
        "pub_like_4booster": _lgbm(4),
        "lambdarank": _lambdarank,
        "logreg": _logreg,
        "random_sham": _random,
    }


def zgroup(score, g):
    """z-score inside each candidate list, the same shape standard list fusion uses.

    Groups are contiguous in the held-out slice only by luck, so normalize by group id rather than
    by row blocks; a zero-variance group is left at zero instead of dividing by itself.
    """
    out = np.zeros_like(np.asarray(score, dtype="float64"))
    for gi in np.unique(g):
        m = g == gi
        v = np.asarray(score, dtype="float64")[m]
        sd = v.std()
        out[m] = (v - v.mean()) / (sd if sd > 0 else 1.0)
    return out


def blend(zs, ws):
    return sum(w * z for w, z in zip(ws, zs))


def rrf(pairs, k_const=25):
    """Reciprocal-rank-fusion over the same candidate lists, the other fusion shape on this board."""
    n = len(pairs[0][0])
    tot = np.zeros(n, dtype="float64")
    for sc, w in pairs:
        order = np.argsort(-sc, kind="stable")
        rank = np.empty(n, dtype="float64")
        rank[order] = np.arange(1, n + 1)
        tot += w / (k_const + rank)
    return tot


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n < 2:
        return 0.0, 0.0, float("nan"), 0
    m = sum(d) / n
    sd = (sum((v - m) ** 2 for v in d) / (n - 1)) ** 0.5
    se = sd / (n ** 0.5)
    return m, se, (m / se if se else float("nan")), sum(1 for v in d if v > 0)


def main():
    z = np.load(NPZ, allow_pickle=False)
    X, y, g = z["X"].astype("float32"), z["Y"].astype("int32"), z["G"].astype("int64")
    n_groups = int(np.unique(g).size)
    pos_per_group = np.bincount(g, weights=y.astype("float64"), minlength=n_groups)
    nopos_groups = int((pos_per_group == 0).sum())
    print("DATA rows=%d cols=%d groups=%d positives=%d groups_without_positive=%d splits=%d"
          % (X.shape[0], X.shape[1], n_groups, int(y.sum()), nopos_groups, N_SPLITS))
    if nopos_groups == n_groups:
        print("INSTRUMENT-FAIL no group carries a positive label")
        return 2

    gkf = GroupKFold(n_splits=N_SPLITS)
    splits = list(gkf.split(X, y, groups=g))
    ledger = {"npz": NPZ, "rows": int(X.shape[0]), "groups": n_groups, "k": K,
              "n_splits": N_SPLITS, "arms": {}, "blends": {}}

    # ---- pass 1: per-arm out-of-fold scores, kept so every blend reuses the same fold rows ----
    oof = {}
    for name, fn in arms().items():
        t0 = time.time()
        scores = np.zeros(len(X), dtype="float64")
        per_fold = []
        try:
            for tr, te in splits:
                s = np.asarray(fn(X[tr], y[tr], g[tr], X[te]), dtype="float64")
                scores[te] = s
                per_fold.append(eval_groups(s, y[te], g[te]))
        except Exception as e:
            print("ARM_FAIL %-20s %s: %s" % (name, type(e).__name__, str(e)[:200]))
            continue
        mrr, hit, ns, nopos, _ = eval_groups(scores, y, g)
        fm = [p[0] for p in per_fold]
        print("ARM %-20s oof_mrr@25=%.6f sd=%.6f hit@25=%.4f groups_scored=%d groups_nopos=%d secs=%.1f"
              % (name, mrr, float(np.std(fm)), hit, ns, nopos, time.time() - t0))
        if ns != n_groups - nopos_groups or nopos != nopos_groups:
            print("ARM_DENOM_MISMATCH %s scored=%d nopos=%d expected=%d/%d"
                  % (name, ns, nopos, n_groups - nopos_groups, nopos_groups))
            return 2
        oof[name] = scores
        ledger["arms"][name] = {"oof_mrr_at_k": mrr, "fold_mrr": fm, "hit_at_k": hit,
                                "groups_scored": ns, "groups_nopos": nopos,
                                "secs": round(time.time() - t0, 1)}

    need = [a for a in ("pub_like_4booster", "lambdarank", "logreg") if a in oof]
    if "lambdarank" not in oof:
        print("INSTRUMENT-FAIL lambdarank arm missing, nothing to blend onto")
        return 2
    np.savez_compressed(OOFS, **{("oof_" + k): v for k, v in oof.items()},
                        g=g, y=y)
    print("OOFS_SAVED %s arms=%s sha=%s" % (OOFS, ",".join(sorted(oof)),
          hashlib.sha256(np.concatenate([oof[a] for a in sorted(oof)])).hexdigest()[:16]))

    zg = {a: zgroup(oof[a], g) for a in oof}

    # ---- control 1: identity. blending an arm with itself must be that arm, bit for bit ----
    ident = blend([zg["lambdarank"], zg["lambdarank"]], [0.5, 0.5])
    base = zg["lambdarank"]
    bad = []
    for gi in np.unique(g):
        m = g == gi
        if int(np.argmax(-ident[m])) != int(np.argmax(-base[m])):
            bad.append(int(gi))
    print("CONTROL_IDENTITY max_abs_diff=%.3e differing_rank1_groups=%d of %d %s"
          % (np.max(np.abs(ident - base)), len(bad), n_groups,
             "OK" if not bad and np.max(np.abs(ident - base)) == 0.0 else "FAIL"))
    ledger["control_identity"] = {"max_abs_diff": float(np.max(np.abs(ident - base))),
                                  "differing_rank1_groups": len(bad)}

    # ---- control 2: the sham arm must not beat a real one ----
    sham = ledger["arms"].get("random_sham", {}).get("oof_mrr_at_k")
    real = ledger["arms"]["lambdarank"]["oof_mrr_at_k"]
    print("CONTROL_SHAM random_mrr=%s lambdarank_mrr=%s %s"
          % ("%.6f" % sham if sham is not None else "missing", "%.6f" % real,
             "OK" if sham is not None and sham < real else "FAIL"))
    ledger["control_sham"] = {"random": sham, "lambdarank": real}

    # ---- pass 2: blends, each judged against lambdarank alone on the same folds ----
    cands = []
    for w in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        cands.append(("lr_logreg_w%.2f" % w,
                      blend([zg["lambdarank"], zg["logreg"]], [1.0 - w, w])))
    for w in (0.10, 0.20, 0.30, 0.50):
        cands.append(("lr_pub_w%.2f" % w,
                      blend([zg["lambdarank"], zg["pub_like_4booster"]], [1.0 - w, w])))
    cands.append(("rrf_lr_logreg", rrf([(oof["lambdarank"], 1.0), (oof["logreg"], 0.5)], K)))
    cands.append(("rrf_lr_pub", rrf([(oof["lambdarank"], 1.0),
                                     (oof["pub_like_4booster"], 0.5)], K)))

    rows = []
    for name, sc in cands:
        per_fold = [eval_groups(sc[te], y[te], g[te])[0] for tr, te in splits]
        mrr, hit, ns, nopos, _ = eval_groups(sc, y, g)
        if ns != n_groups - nopos_groups:
            print("BLEND_DENOM_MISMATCH %s scored=%d" % (name, ns))
            continue
        m, se, t, won = paired(per_fold, ledger["arms"]["lambdarank"]["fold_mrr"])
        print("BLEND %-18s oof_mrr@25=%.6f delta_vs_lambdarank=%+.6f paired_t=%.2f se=%.6f "
              "folds_won=%d/%d groups_scored=%d" % (name, mrr, m, t, se, won, N_SPLITS, ns))
        rows.append((name, mrr, m, t, won))
        ledger["blends"][name] = {"oof_mrr_at_k": mrr, "delta_vs_lambdarank": m, "t": t,
                                  "se": se, "folds_won": won, "fold_mrr": per_fold}

    best = max(rows, key=lambda r: r[1]) if rows else None
    if best:
        print("DECIDE best=%s oof=%.6f delta=%+.6f t=%.2f folds_won=%d/%d -> %s"
              % (best[0], best[1], best[2], best[3], best[4], N_SPLITS,
                 "BLEND_LICENSES_ONE_DRAW" if (best[2] > 0 and best[3] >= 3.0
                                               and best[4] >= int(0.8 * N_SPLITS))
                 else "NO_ADMISSION_keep_lambdarank_alone"))
        ledger["decide"] = {"best": best[0], "delta": best[2], "t": best[3],
                            "folds_won": best[4], "n_splits": N_SPLITS,
                            "gate": "delta>0 and t>=3 and folds_won>=0.8*N",
                            "admitted": bool(best[2] > 0 and best[3] >= 3.0
                                             and best[4] >= int(0.8 * N_SPLITS))}
    else:
        print("DECIDE no blend arm completed -> NOT_MEASURED")
        ledger["decide"] = {"admitted": False, "reason": "no blend arm completed"}
    with open(OUT, "w") as fh:
        json.dump(ledger, fh, indent=1)
    print("FUSE_DONE out=%s arms=%d blends=%d" % (OUT, len(ledger["arms"]), len(ledger["blends"])))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
