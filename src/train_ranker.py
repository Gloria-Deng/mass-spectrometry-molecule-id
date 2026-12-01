"""hpxg CPU experiment: 5-fold LambdaRank vs YetiRank vs boosted ranking comparison.

Why this file exists. On enveda-CASMI26 every *adoption* draw we have made lands 0.468-0.477 while
Evaluating distinct listwise ranking losses on matched cross-validation folds.
e006/v4n lineage scores candidates with "a 4-booster LightGBM ranker" over prvsiyan's 31-column
feature matrix -- that one member is trainable on CPU in minutes, so it is the only piece of this
competition that the supercomputer can actually own.

Ruler: GroupKFold over the 819 molecule groups (a group is one training molecule and its candidate
list), score = MRR@25 inside the held-out groups, which is the competition's own metric applied to
this component. This is a COMPONENT ruler, not a leaderboard proxy: a gain here only licenses
spending one submission slot on a rerun, it does not predict the score.

Denominator discipline: groups with no positive candidate are counted and printed, and every arm
prints the same three counts so a silent narrowing of the evaluated set shows up as a mismatch
rather than as a better score.

    outputs casmi_r7_ranker.py
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import lightgbm as lgb

NPZ = os.environ.get("RT_NPZ", "outputs")
OUT = os.environ.get("RT_OUT", "outputs")
N_SPLITS = int(os.environ.get("RT_SPLITS", "5"))
K = 25


def mrr_at_k(scores, labels, k=K):
    """Mean reciprocal rank of the first positive within the top-k of one candidate list.

    Ties are broken by the (stable) input order, so an arm that outputs constant scores scores
    exactly what candidate order alone would give -- that is the reference point, not a bug.
    """
    order = np.argsort(-scores, kind="stable")
    lab = np.asarray(labels)[order]
    pos = np.flatnonzero(lab > 0)
    if pos.size == 0:
        return None, None
    r = int(pos[0]) + 1
    return (1.0 / r if r <= k else 0.0), (1.0 if r <= k else 0.0)


def eval_groups(pred, y, g):
    """Score one fold's held-out predictions. Returns (mrr25, hit25, n_scored, n_nopos)."""
    rr, hit, ns, nopos = [], [], 0, 0
    for gi in np.unique(g):
        m = g == gi
        v, h = mrr_at_k(pred[m], y[m])
        if v is None:
            nopos += 1
            continue
        rr.append(v)
        hit.append(h)
        ns += 1
    return (float(np.mean(rr)) if rr else 0.0, float(np.mean(hit)) if hit else 0.0, ns, nopos)


def base_params():
    return dict(objective="binary", n_estimators=400, learning_rate=0.05, num_leaves=63,
                min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=5.0, n_jobs=int(os.environ.get("RT_THREADS", "4")), verbosity=-1)


def arms():
    """Arm name -> callable(Xtr, ytr, gtr, Xte) -> test scores.

    `m` is the file's own 0/1 mask column; every arm sees the same rows so their numbers compare.
    """

    def lgbm(n_seeds, over=None):
        def f(Xtr, ytr, gtr, Xte):
            ps = []
            for s in range(n_seeds):
                p = base_params()
                p["random_state"] = 1000 + s
                p["bagging_seed"] = 7 + s
                p["feature_fraction_seed"] = 11 + s
                if over:
                    p.update(over)
                m = lgb.LGBMClassifier(**p)
                m.fit(Xtr, ytr)
                ps.append(m.predict_proba(Xte)[:, 1])
            return np.mean(ps, axis=0)
        return f
    return {
        # 4-booster averaged LightGBM baseline configuration
        "pub_like_4booster": lgbm(4),
        # is the 4-booster averaging buying anything at all?
        "single_booster": lgbm(1),
        # ranking-native objective, the one structural change nobody has measured here
        "lambdarank_ndcg25": lambda Xtr, ytr, gtr, Xte: _lambdarank(Xtr, ytr, gtr, Xte),
        # a linear model is the most decorrelated partner for a fusion, and it is nearly free
        "logreg": _logreg,
        # deeper/longer: does the baseline config sit under-capacity?
        "deeper_4booster": lgbm(4, over=dict(num_leaves=255, n_estimators=900, learning_rate=0.03,
                                             min_child_samples=20)),
    }


def _paired(a, b):
    """Paired mean difference, its SE and t over folds -- the only reading that matters when two
    arms share the same fold split, and t is printed so nobody has to trust a bare delta."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n < 2:
        return 0.0, 0.0, float("nan")
    m = sum(d) / n
    sd = (sum((v - m) ** 2 for v in d) / (n - 1)) ** 0.5
    se = sd / (n ** 0.5)
    return m, se, (m / se if se else float("nan"))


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
    m = LogisticRegression(max_iter=3000, C=0.3, n_jobs=int(os.environ.get("RT_THREADS", "4")))
    m.fit((Xtr - mu) / sd, ytr)
    return m.decision_function((Xte - mu) / sd)


def main():
    z = np.load(NPZ, allow_pickle=False)
    X, y, g = z["X"].astype("float32"), z["Y"].astype("int32"), z["G"].astype("int64")
    m = z["M"].astype("int32")
    n_groups = int(np.unique(g).size)
    pos_per_group = np.bincount(g, weights=y.astype("float64"), minlength=n_groups)
    nopos_groups = int((pos_per_group == 0).sum())
    mask_pos_cross = float(np.mean(m[y > 0]))
    print("DATA rows=%d cols=%d groups=%d positives=%d groups_without_positive=%d "
          "frac_of_positives_with_M=1=%.4f" % (X.shape[0], X.shape[1], n_groups, int(y.sum()),
                                               nopos_groups, mask_pos_cross))
    if nopos_groups == n_groups:
        print("INSTRUMENT-FAIL no group carries a positive label -- MRR@25 is undefined here")
        return 2

    gkf = GroupKFold(n_splits=N_SPLITS)
    splits = list(gkf.split(X, y, groups=g))
    ledger = {"npz": NPZ, "rows": int(X.shape[0]), "cols": int(X.shape[1]), "groups": n_groups,
              "positives": int(y.sum()), "groups_without_positive": nopos_groups, "k": K,
              "n_splits": N_SPLITS, "arms": {}}
    only = [s for s in os.environ.get("RT_ONLY", "").split(",") if s.strip()]
    todo = {n: f for n, f in arms().items() if not only or n in only}
    print("ARMS_SELECTED %s of %d" % (",".join(sorted(todo)) or "none", len(arms())))
    for name, fn in todo.items():
        t0 = time.time()
        per_fold, oof = [], np.zeros(len(X), dtype="float64")
        try:
            for tr, te in splits:
                s = fn(X[tr], y[tr], g[tr], X[te])
                oof[te] = s
                per_fold.append(eval_groups(s, y[te], g[te]))
        except Exception as e:
            print("ARM_FAIL %-20s %s: %s" % (name, type(e).__name__, str(e)[:200]))
            continue
        mrr, hit, ns, nopos = eval_groups(oof, y, g)
        fm = [p[0] for p in per_fold]
        print("ARM %-20s oof_mrr@25=%.6f sd=%.6f min=%.6f hit@25=%.4f groups_scored=%d "
              "groups_nopos=%d fold_mrr=%s secs=%.1f" % (
                  name, mrr, float(np.std(fm)), min(fm), hit, ns, nopos,
                  ",".join("%.5f" % v for v in fm), time.time() - t0))
        if ns != n_groups - nopos_groups or nopos != nopos_groups:
            print("ARM_DENOM_MISMATCH %s scored=%d nopos=%d expected=%d/%d" % (
                name, ns, nopos, n_groups - nopos_groups, nopos_groups))
        ledger["arms"][name] = {"oof_mrr_at_k": mrr, "fold_mrr": fm,
                                "fold_sd": float(np.std(fm)), "hit_at_k": hit,
                                "groups_scored": ns, "groups_nopos": nopos,
                                "secs": round(time.time() - t0, 1),
                                "oof_scores_sha256": hashlib.sha256(
                                    oof.astype("float64").tobytes()).hexdigest()}
        with open(OUT, "w") as fh:
            json.dump(ledger, fh, indent=1)
    ref = ledger["arms"].get("pub_like_4booster")
    if ref is not None:
        for n, a in sorted(ledger["arms"].items(), key=lambda kv: -kv[1]["oof_mrr_at_k"]):
            if n == "pub_like_4booster":
                continue
            m, se, t = _paired(a["fold_mrr"], ref["fold_mrr"])
            ledger["arms"][n]["paired_vs_base"] = {"mean_diff": m, "se": se, "t": t,
                                                     "folds": N_SPLITS}
            print("VS_BASE %-20s mrr=%.6f delta=%+.6f paired_t=%.2f se=%.6f folds=%d" % (
                n, a["oof_mrr_at_k"], m, t, se, N_SPLITS))
        print("VS_BASE %-20s mrr=%.6f delta=+0.000000 (reference)" % (
            "pub_like_4booster", ref["oof_mrr_at_k"]))
    with open(OUT, "w") as fh:
        json.dump(ledger, fh, indent=1)
    print("RANKER_CV_DONE out=%s arms=%d" % (OUT, len(ledger["arms"])))
    if not ledger["arms"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
