"""CASMI R30：用官方 MassSpecGym 训练质量可行性残差重排器。

只使用 CC-BY-4.0 的 MIST 数据；不读取 NIST。20 ppm 直接离子/中性损失匹配，
26 个候选相对特征，LightGBM LambdaRank 学习 top-25 内残差。所有重计算由 Slurm 执行。
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.warning")
H_MASS = 1.00782503223
E_MASS = 0.000548579909
NA_MASS = 22.9897692820
ADDUCT_OFFSETS = {"[M+H]+": H_MASS - E_MASS, "[M+Na]+": NA_MASS - E_MASS}
FEATURE_NAMES = [
    "s_minus_mean", "s_z", "s_minus_max", "s_softmax", "s_std",
    "g_minus_mean", "g_z", "g_minus_max", "g_softmax", "g_std",
    "matched_count", "matched_fraction", "log_edge_count", "edges_per_matched",
    "unambiguous_fraction", "intensity_coverage", "exclusive_intensity",
    "exclusive_fraction", "mean_matched_mz", "low_mz_intensity",
    "middle_mz_intensity", "high_mz_intensity", "near_precursor_intensity",
] + [x + "_minus_mean" for x in [
    "matched_count", "matched_fraction", "log_edge_count", "edges_per_matched",
    "unambiguous_fraction", "intensity_coverage", "exclusive_intensity",
    "exclusive_fraction", "mean_matched_mz", "low_mz_intensity",
    "middle_mz_intensity", "high_mz_intensity", "near_precursor_intensity",
]]
_POOL = None


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_json(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(obj, default=convert, separators=(",", ":")), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def zscore(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / max(float(v.std()), 0.02)


def score_features(v):
    v = np.asarray(v, dtype=np.float64)
    e = np.exp(v - v.max())
    return np.column_stack([v - v.mean(), zscore(v), v - v.max(),
                            e / e.sum(), np.full(len(v), v.std())])


def fragment_masses(mol, cap=64):
    """确定性碎片：非环单键一刀，以及同环两刀；最多 64 个中性质量。"""
    out = []
    bonds = list(mol.GetBonds())
    for b in bonds:
        if b.GetIsAromatic() or b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        try:
            frags = Chem.FragmentOnBonds(mol, [b.GetIdx()], addDummies=False)
            for f in Chem.GetMolFrags(frags, asMols=True, sanitizeFrags=False):
                out.append(float(rdMolDescriptors.CalcExactMolWt(f)))
        except Exception:
            pass
    for ring in mol.GetRingInfo().AtomRings():
        rb = []
        for i in range(len(ring)):
            b = mol.GetBondBetweenAtoms(ring[i], ring[(i + 1) % len(ring)])
            if b is not None:
                rb.append(b.GetIdx())
        for i in range(len(rb)):
            for j in range(i + 1, len(rb)):
                if len(out) >= cap:
                    break
                try:
                    frags = Chem.FragmentOnBonds(mol, [rb[i], rb[j]], addDummies=False)
                    for f in Chem.GetMolFrags(frags, asMols=True, sanitizeFrags=False):
                        out.append(float(rdMolDescriptors.CalcExactMolWt(f)))
                except Exception:
                    pass
    out = np.round(np.asarray(out[:cap], dtype=np.float64), 6)
    return np.unique(out)


def _pool_task(item):
    key, smiles = item
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        ik = Chem.MolToInchiKey(mol)[:14]
        mass = float(Descriptors.ExactMolWt(mol))
        heavy = int(mol.GetNumHeavyAtoms())
        isotopic = any(a.GetIsotope() for a in mol.GetAtoms())
        frags = fragment_masses(mol)
        canonical = Chem.MolToSmiles(mol)
        return canonical, dict(smiles=canonical, ik=ik, mass=mass, heavy=heavy,
                               isotopic=isotopic, frags=frags)
    except Exception:
        return None


def load_queries(data_dir, limit_train, limit_val):
    df = pd.read_csv(data_dir / "MassSpecGym1.5.tsv", sep="\t")
    df["key"] = df["inchikey"].astype(str).str[:14]
    candidates = load_json(data_dir / "MassSpecGym1.5_retrieval_candidates_mass.json")
    selected = []
    for fold, limit in [("train", limit_train), ("val", limit_val)]:
        part = df[df["fold"] == fold].sort_values("identifier").drop_duplicates("key")
        if limit:
            part = part.head(limit)
        for r in part.itertuples():
            if str(r.adduct) not in ADDUCT_OFFSETS:
                continue
            raw = candidates.get(str(r.smiles))
            if not raw:
                continue
            truth_mol = Chem.MolFromSmiles(str(r.smiles))
            if truth_mol is None:
                continue
            truth = Chem.MolToSmiles(truth_mol)
            canonical, mols = [truth], [truth_mol]
            seen = {truth}
            for s in raw:
                mol = Chem.MolFromSmiles(str(s))
                if mol is None:
                    continue
                c = Chem.MolToSmiles(mol)
                if c not in seen:
                    seen.add(c); canonical.append(c); mols.append(mol)
            if len(canonical) < 2:
                continue
            truth_fp = AllChem.GetMorganFingerprintAsBitVect(truth_mol, 2, nBits=2048)
            sims = np.asarray([DataStructs.TanimotoSimilarity(truth_fp,
                                AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)) for m in mols])
            order = np.argsort(-sims, kind="stable")
            negatives = []
            for j in order:
                if canonical[j] == truth:
                    continue
                try:
                    ik = Chem.MolToInchiKey(mols[j])[:14]
                except Exception:
                    ik = ""
                if ik and ik != str(r.key):
                    negatives.append(canonical[j])
                if len(negatives) >= 24:
                    break
            if len(negatives) < 24:
                for j in order:
                    c = canonical[j]
                    if c != truth and c not in negatives:
                        negatives.append(c)
                    if len(negatives) >= 24:
                        break
            chosen = [truth] + negatives[:24]
            if len(chosen) < 2:
                continue
            mz = np.asarray([float(x) for x in str(r.mzs).split(",") if x], dtype=np.float64)
            it = np.asarray([float(x) for x in str(r.intensities).split(",") if x], dtype=np.float64)
            if len(mz) != len(it) or not len(mz):
                continue
            order = np.argsort(-it)[:100]
            selected.append(dict(spec=str(r.identifier), key=str(r.key), fold=fold,
                                 adduct=str(r.adduct), neutral=float(r.parent_mass),
                                 precursor=float(r.precursor_mz), mz=mz[order], intensity=it[order],
                                 candidates=chosen))
    return selected


def prepare(args):
    data_dir = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(data_dir / "MassSpecGym1.5.tsv", sep="\t", usecols=["identifier"])
    queries = load_queries(data_dir, args.train_limit, args.val_limit)
    tasks = [(s, s) for s in sorted({s for q in queries for s in q["candidates"]})]
    pool = {}
    t0 = time.time()
    with mp.Pool(args.workers) as p:
        for i, res in enumerate(p.imap(_pool_task, tasks, chunksize=16), 1):
            if res is not None:
                pool[res[0]] = res[1]
            if i % 1000 == 0:
                print("[prepare]", i, "/", len(tasks), "pool", len(pool), "seconds", round(time.time() - t0, 1), flush=True)
    keys = sorted(pool)
    masses = np.asarray([pool[k]["mass"] for k in keys], dtype=np.float64)
    payload = dict(keys=keys, pool=pool, masses=masses, version="r30-mass-feasibility-v1.6-hardneg")
    save_json(out / "pool.json", payload)
    save_json(out / "queries.json", queries)
    report = dict(stage="prepare", utc=now(), labels=len(labels), unique_pool=len(pool),
                  conditional_shortlist=True,
                  negative_selection="top24 Morgan-Tanimoto different InChIKey14",
                  queries=len(queries), train=sum(q["fold"] == "train" for q in queries),
                  val=sum(q["fold"] == "val" for q in queries), workers=args.workers,
                  seconds=time.time() - t0, pool_sha256=sha256(out / "pool.json"),
                  queries_sha256=sha256(out / "queries.json"),
                  table_sha256=sha256(data_dir / "MassSpecGym1.5.tsv"),
                  candidates_sha256=sha256(data_dir / "MassSpecGym1.5_retrieval_candidates_mass.json"))
    (out / "prepare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def _init_worker(pool_path):
    global _POOL
    _POOL = load_json(pool_path)
    _POOL["masses"] = np.asarray(_POOL["masses"], dtype=np.float64)
    for c in _POOL["pool"].values():
        c["frags"] = np.asarray(c["frags"], dtype=np.float64)


def _near(sorted_values, x, ppm):
    tol = abs(x) * ppm * 1e-6
    lo = np.searchsorted(sorted_values, x - tol, side="left")
    hi = np.searchsorted(sorted_values, x + tol, side="right")
    return lo, hi


def _support(mz, intensity, precursor, adduct, cand):
    frags = cand["frags"]
    if not len(frags):
        return np.zeros(len(mz), dtype=np.int32)
    h = np.arange(-2, 3, dtype=np.float64) * H_MASS
    direct = (frags[:, None] + ADDUCT_OFFSETS[adduct] + h[None, :]).ravel()
    loss = (cand["mass"] - frags[:, None] + h[None, :]).ravel()
    ids = np.arange(len(direct), dtype=np.int32)
    od = np.argsort(direct)
    ol = np.argsort(loss)
    direct, direct_ids = direct[od], ids[od]
    loss, loss_ids = loss[ol], ids[ol]
    counts = np.zeros(len(mz), dtype=np.int32)
    for i, x in enumerate(mz):
        lo, hi = _near(direct, x, 20.0)
        a = direct_ids[lo:hi]
        lo, hi = _near(loss, precursor - x, 20.0)
        b = loss_ids[lo:hi]
        counts[i] = len(a) if not len(b) else (len(b) if not len(a) else len(np.union1d(a, b)))
    return counts


def query_features(q, shortlist=25):
    global _POOL
    q["mz"] = np.asarray(q["mz"], dtype=np.float64)
    q["intensity"] = np.asarray(q["intensity"], dtype=np.float64)
    pool = _POOL["pool"]
    cand_keys = list(q["candidates"])[:shortlist]
    if len(cand_keys) < 2 or any(k not in pool for k in cand_keys):
        return None
    cands = [pool[k] for k in cand_keys]
    if any(c["heavy"] > 60 or c["isotopic"] for c in cands):
        return None
    mz = q["mz"]
    w = np.sqrt(np.maximum(q["intensity"], 0.0))
    W = max(float(w.sum()), 1e-12)
    P = max(len(mz), 1)
    edges = np.asarray([_support(mz, w, q["precursor"], q["adduct"], c) for c in cands], dtype=np.float64)
    supports = edges > 0
    med = np.partition(supports.astype(np.float64), (len(cands) - 1) // 2, axis=0)[(len(cands) - 1) // 2]
    kappa = 0.1 * math.log1p(math.exp(10.0))
    coverage = ((supports.astype(np.float64) - med[None, :]).clip(min=0) * kappa * w[None, :]).sum(axis=1) / W
    cand_mass = np.asarray([c["mass"] for c in cands], dtype=np.float64)
    base_raw = -np.abs(cand_mass - q["neutral"]) / np.maximum(cand_mass, 1.0) * 1e6
    base = zscore(base_raw)
    g = base + 0.25 * zscore(coverage)
    X = [score_features(base), score_features(g)]
    mass = []
    for j in range(len(cands)):
        h = supports[j]
        e = edges[j]
        n = float(h.sum())
        exclusive = h & (supports.sum(axis=0) == 1)
        mean_mz = float((mz * h).sum() / n) if n else 0.0
        vals = [
            n, n / P, math.log1p(float(e.sum())), float(e.sum() / n) if n else 0.0,
            float((e == 1).sum() / n) if n else 0.0,
            float((w * h).sum() / W), float((w * exclusive).sum() / W),
            float(exclusive.sum() / P), mean_mz,
            float((w * h * (mz / q["precursor"] < 1 / 3)).sum() / W),
            float((w * h * ((mz / q["precursor"] >= 1 / 3) & (mz / q["precursor"] < 2 / 3))).sum() / W),
            float((w * h * (mz / q["precursor"] >= 2 / 3)).sum() / W),
            float((w * h * (mz / q["precursor"] >= 0.9)).sum() / W),
        ]
        mass.append(vals)
    mass = np.asarray(mass, dtype=np.float64)
    X.append(mass)
    X.append(mass - mass.mean(axis=0, keepdims=True))
    x = np.concatenate(X, axis=1).astype(np.float32)
    if x.shape != (len(cands), 36) or not np.isfinite(x).all():
        raise ValueError("bad feature shape or nonfinite values")
    y = np.asarray([pool[k]["ik"] == q["key"] for k in cand_keys], dtype=np.int8)
    return dict(x=x, y=y, base=base.astype(np.float64), keys=cand_keys,
                truth=q["key"], spec=q["spec"], fold=q["fold"], ppm=base_raw)


def build_dataset(args):
    import lightgbm as lgb
    root = Path(args.root)
    load_json(root / "pool.json")
    queries = load_json(root / "queries.json")
    t0 = time.time()
    all_rows = []
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(str(root / "pool.json"),)) as p:
        for i, res in enumerate(p.imap(query_features, queries, chunksize=4), 1):
            if res is not None:
                all_rows.append(res)
            if i % 500 == 0:
                print("[features]", i, "/", len(queries), "kept", len(all_rows),
                      "seconds", round(time.time() - t0, 1), flush=True)
    train = [r for r in all_rows if r["fold"] == "train" and r["y"].any()]
    val = [r for r in all_rows if r["fold"] == "val"]
    X = np.concatenate([r["x"] for r in train])
    y = np.concatenate([r["y"] for r in train])
    base = np.concatenate([r["base"] for r in train])
    groups = [len(r["y"]) for r in train]
    models = []
    control_models = []
    common = dict(objective="lambdarank", metric="ndcg", label_gain=[0, 1],
                  lambdarank_truncation_level=5, num_leaves=15, max_depth=4,
                  min_data_in_leaf=50, learning_rate=0.03, feature_fraction=0.8,
                  lambda_l2=10.0, verbosity=-1, num_threads=args.workers)
    for seed in [11, 29, 47]:
        ds = lgb.Dataset(X, label=y, group=groups, init_score=base,
                         feature_name=FEATURE_NAMES, free_raw_data=False)
        model = lgb.train(common, ds, num_boost_round=50, keep_training_booster=True)
        path = root / ("mass_feasibility_seed%d.txt" % seed)
        model.save_model(str(path))
        models.append(model)
        print("[train] seed", seed, "saved", path, flush=True)
    for seed in [11, 29, 47]:
        ds = lgb.Dataset(X[:, :10], label=y, group=groups, init_score=base,
                         feature_name=FEATURE_NAMES[:10], free_raw_data=False)
        model = lgb.train(common, ds, num_boost_round=50, keep_training_booster=True)
        control_models.append(model)
        print("[train] score-only control seed", seed, flush=True)

    def metrics(rows, use_model, models_used=None):
        rr = []
        top1 = 0
        damage = 0
        baseline_correct = 0
        for r in rows:
            score = r["base"].copy()
            if use_model:
                used = models if models_used is None else models_used
                xx = r["x"] if models_used is None else r["x"][:, :10]
                score += np.mean([m.predict(xx, num_iteration=50) for m in used], axis=0)
            order = np.argsort(-score, kind="stable")
            positives = np.flatnonzero(r["y"] == 1)
            rank = min(int(np.flatnonzero(order == j)[0]) + 1 for j in positives) if len(positives) else 0
            rr.append(1.0 / rank if rank else 0.0)
            top1 += rank == 1
            if rank == 1:
                baseline_correct += 1
                if use_model and not r["y"][order[0]]:
                    damage += 1
        return dict(n=len(rows), candidate_recall25=float(np.mean([r["y"].any() for r in rows])),
                    mrr25=float(np.mean(rr)), r1=top1 / max(len(rows), 1),
                    damage_rate=damage / max(baseline_correct, 1))
    report = dict(stage="train", utc=now(), train_queries=len(train), val_queries=len(val),
                  script_sha256=sha256(Path(__file__)),
                  conditional_shortlist=True,
                  negative_selection="top24 Morgan-Tanimoto different InChIKey14",
                  baseline=metrics(val, False), reranked=metrics(val, True),
                  score_only_control=metrics(val, True, control_models),
                  seconds=time.time() - t0, workers=args.workers,
                  model_sha256={p.name: sha256(p) for p in root.glob("mass_feasibility_seed*.txt")})
    report["delta_mrr25"] = report["reranked"]["mrr25"] - report["baseline"]["mrr25"]
    report["delta_r1"] = report["reranked"]["r1"] - report["baseline"]["r1"]
    report["control_delta_mrr25"] = report["score_only_control"]["mrr25"] - report["baseline"]["mrr25"]
    report["mass_feature_increment"] = report["delta_mrr25"] - report["control_delta_mrr25"]
    report["go"] = bool(report["delta_mrr25"] > 0 and report["mass_feature_increment"] > 0
                        and report["reranked"]["damage_rate"] <= 0.08)
    (root / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def selftest(_args):
    # 乙醇碎片必须能解释它自己的一个直接离子；错误质量必须零支持。
    mol = Chem.MolFromSmiles("CCO")
    cand = dict(mass=float(Descriptors.ExactMolWt(mol)), frags=fragment_masses(mol), heavy=3, isotopic=False)
    assert len(cand["frags"]) > 0
    peak = float(cand["frags"][0] + ADDUCT_OFFSETS["[M+H]+"])
    neutral = cand["mass"]
    precursor = neutral + ADDUCT_OFFSETS["[M+H]+"]
    ok = _support(np.asarray([peak]), np.asarray([1.0]), precursor, "[M+H]+", cand)
    bad = _support(np.asarray([peak + 0.37]), np.asarray([1.0]), precursor, "[M+H]+", cand)
    assert ok[0] > 0 and bad[0] == 0
    assert len(FEATURE_NAMES) == 36
    global _POOL
    items = [_pool_task((s, s)) for s in ["CCO", "CCN"]]
    _POOL = {"pool": {k: v for k, v in items}, "masses": np.asarray([v["mass"] for _, v in items])}
    q = dict(mz=np.asarray([peak]), intensity=np.asarray([1.0]), precursor=precursor,
             neutral=neutral, adduct="[M+H]+", key=_POOL["pool"]["CCO"]["ik"],
             candidates=["CCO", "CCN"], spec="synthetic", fold="train")
    feat = query_features(q)
    assert feat is not None and feat["x"].shape == (2, 36) and feat["y"].any()
    print("SELFTEST_OK fragment_support", int(ok[0]), "wrong_support", int(bad[0]),
          "query_features", feat["x"].shape, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["selftest", "prepare", "train"])
    ap.add_argument("--data", default="outputs")
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--train-limit", type=int, default=8000)
    ap.add_argument("--val-limit", type=int, default=3000)
    args = ap.parse_args()
    if args.stage == "selftest":
        selftest(args)
    elif args.stage == "prepare":
        prepare(args)
    else:
        build_dataset(args)


if __name__ == "__main__":
    main()
