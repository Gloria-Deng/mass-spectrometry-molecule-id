"""Score candidates with 2-seed 56-ch TimsNP-EdgeAttnDAG-V14 + 3-seed GenFwdDAG-V12 + NeuralRRKM-V1."""
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch


@torch.inference_mode()
def score_forward_dags(assets, comp, before, active_ids, max_seconds=2400):
    t0 = time.monotonic()
    v14_dir = next(Path(assets).rglob("final_v14_timsnp_dag.pt"), None)
    rrkm_dir = next(Path(assets).rglob("v12_ep18_best.pt"), None)
    v10_dir = next(Path(assets).rglob("v10_fwdfrag_kit.py"), None)
    if v14_dir is None or rrkm_dir is None or v10_dir is None:
        print("Forward DAG assets missing:", v14_dir, rrkm_dir, v10_dir, flush=True)
        return {}
    v14_dir = v14_dir.parent
    rrkm_dir = rrkm_dir.parent
    v10_dir = v10_dir.parent

    for p in (str(v14_dir), str(rrkm_dir), str(v10_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import v6_phys_kit as kit6
    import ms_edge_attn_dag_v14 as v14_mod
    import ms_gen_fwd_dag_v12 as v12_mod
    import ms_neural_rrkm_v1 as rrkm_mod

    gpath = rrkm_dir / "comb_frag_gnn_kit.py"
    gsrc = gpath.read_text()
    if sys.version_info < (3, 10):
        for part in ("lo", "hi"):
            expr = f"int(all_{part}[k])"
            gsrc = gsrc.replace(expr + ".bit_count()", f"bin({expr}).count('1')")
    gkit = types.ModuleType("comb_frag_gnn_kit")
    gkit.__file__ = str(gpath)
    exec(compile(gsrc, str(gpath), "exec"), gkit.__dict__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Load 2-seed TimsNP-EdgeAttnDAG-V14 (final + best_cv)
    v14_models = []
    for fname, wt in [("final_v14_timsnp_dag.pt", 0.65), ("best_cv_v14_timsnp_dag.pt", 0.35)]:
        p = v14_dir / fname
        if p.is_file():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m = v14_mod.TimsNPEdgeAttnDAGV14(ck["cfg"])
            sd = ck.get("state_dict") or ck.get("model_state_dict")
            m.load_state_dict({k: v.float() for k, v in sd.items()})
            v14_models.append((m.eval().to(device), wt))
    if v14_models:
        wsum = sum(w for _, w in v14_models)
        v14_models = [(m, w / wsum) for m, w in v14_models]

    # Load 3-seed GenFwdDAG-V12 + NeuralRRKM-V1
    v12_models = []
    for fname in ("v12_ep18_best.pt", "v12b_ep14_best.pt", "v12c_ep24_final.pt"):
        p = rrkm_dir / fname
        if p.is_file():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m = v12_mod.GenFwdDAGV12(ck["cfg"])
            m.load_state_dict(ck["state_dict"])
            v12_models.append(m.eval().to(device))

    rrkm_model = None
    rp = rrkm_dir / "rrkm_v1_ep20_best.pt"
    if rp.is_file():
        ck = torch.load(rp, map_location="cpu", weights_only=False)
        rrkm_model = rrkm_mod.NeuralRRKMV1(ck["cfg"])
        rrkm_model.load_state_dict(ck["state_dict"])
        rrkm_model.eval().to(device)

    print(f"Loaded forward DAG ensemble on {device}: {len(v14_models)} V14 + {len(v12_models)} V12 + {int(rrkm_model is not None)} RRKM", flush=True)

    target_ids = set(active_ids)
    if not target_ids:
        return {}

    table = pd.read_parquet(Path(comp) / "test.parquet")
    dag_cache = {}
    out = {}
    n_done = 0

    for mid, g in table.groupby("molecule_id", sort=False):
        mid = str(mid)
        if mid not in target_ids or mid not in before:
            continue
        if time.monotonic() - t0 > max_seconds:
            print(f"Forward DAG time guard hit after {n_done} molecules ({time.monotonic()-t0:.1f}s)", flush=True)
            break
        seq = before[mid]
        if len(seq) < 2:
            continue
        try:
            dags = []
            for s in seq:
                if s not in dag_cache:
                    dag_cache[s] = gkit.prepare_comb_dag_mol(s, max_frags=192)
                dags.append(dag_cache[s])
            good = [i for i, dg in enumerate(dags) if dg is not None and dg["F"] > 0]
            if len(good) < 2:
                continue
            gdags = [dags[i] for i in good]
            n = len(gdags)
            gb = kit6.collate_graphs([d["g"] for d in gdags], device)
            max_a = int(gb["max_a"])
            max_f = max(d["F"] for d in gdags)

            m_ret = np.zeros((n, max_f, max_a), dtype=np.float32)
            ff13 = np.zeros((n, max_f, 13), dtype=np.float32)
            fv = np.zeros((n, max_f), dtype=bool)
            db_l, ds_l, dd_l = [], [], []
            for j, d in enumerate(gdags):
                fn = d["F"]
                na = min(d["na"], max_a)
                m_ret[j, :fn, :na] = gkit.unpack_mret(d, d["na"])[:, :na]
                ff13[j, :fn] = d["ff13"]
                fv[j, :fn] = True
                if len(d["dag_src"]) > 0:
                    db_l.append(np.full(len(d["dag_src"]), j, dtype=np.int64))
                    ds_l.append(d["dag_src"].astype(np.int64))
                    dd_l.append(d["dag_dst"].astype(np.int64))

            m_ret_t = torch.from_numpy(m_ret).to(device)
            ff_t = torch.from_numpy(ff13).to(device)
            fv_t = torch.from_numpy(fv).to(device)
            z0 = torch.zeros(0, dtype=torch.long, device=device)
            dag_b = torch.from_numpy(np.concatenate(db_l)).to(device) if db_l else z0
            dag_s = torch.from_numpy(np.concatenate(ds_l)).to(device) if ds_l else z0
            dag_d = torch.from_numpy(np.concatenate(dd_l)).to(device) if dd_l else z0

            # Pre-encode graphs once per V14 model
            v14_enc = []
            for m14, wt in v14_models:
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    enc = m14.encode_graphs(gb, edge_drop=0.0)
                v14_enc.append((m14, wt, enc, enc[4].cpu().numpy()))

            rows = g.to_dict("records")[:24]
            cgroups = defaultdict(list)
            for r in rows:
                ad_s = kit6.canonical_adduct(r["adduct"])
                aid = kit6.adduct_to_index(ad_s)
                pol_i = int(kit6.parse_pol(r.get("ionization_mode", "POSITIVE"), ad_s))
                ce_arr = np.asarray(r.get("collision_energy_ev", []), dtype=float).reshape(-1)
                ce_arr = ce_arr[np.isfinite(ce_arr)]
                cer = round(float(ce_arr.mean()) / 5.0) * 5.0 if len(ce_arr) else 0.0
                ck = 1.0 if len(ce_arr) else 0.0
                cst = 1.0 if len(ce_arr) > 1 else 0.0
                csp = round(float(np.ptp(ce_arr)) / 5.0) * 5.0 if len(ce_arr) else 0.0
                is_t = 1.0 if str(r.get("instrument_type", "timsTOF")) == "timsTOF" else 0.0
                prr = round(float(r["precursor_mz"]), 1)
                cgroups[(ad_s, aid, cer, ck, cst, csp, pol_i, is_t, prr)].append(r)

            u_raw = np.zeros(n, dtype=np.float64)
            w_cal = np.zeros(n, dtype=np.float64)
            w_c10 = np.zeros(n, dtype=np.float64)
            wtot = 0.0
            nsp = 0
            v12_sum = np.zeros(n, dtype=np.float64)
            rrkm_sum = np.zeros(n, dtype=np.float64)
            nsp12 = 0

            for (ad_s, aid, cer, ck, cst, csp, pol_i, is_t, prr), grp in cgroups.items():
                aid_t = torch.full((n,), aid, dtype=torch.long, device=device)
                ce_t = torch.full((n,), float(cer), dtype=torch.float32, device=device)
                ck_t = torch.full((n,), float(ck), dtype=torch.float32, device=device)
                st_t = torch.full((n,), float(cst), dtype=torch.float32, device=device)
                sp_t = torch.full((n,), float(csp), dtype=torch.float32, device=device)
                pol_t = torch.full((n,), float(pol_i), dtype=torch.float32, device=device)
                it_t = torch.full((n,), float(is_t), dtype=torch.float32, device=device)
                pr_t = torch.full((n,), float(prr), dtype=torch.float32, device=device)

                pred14 = None
                fg14 = None
                if v14_enc:
                    _, ch_act14 = v14_mod.get_ion_channel_offsets_v14(ad_s, pol_i)
                    ch_t14 = torch.from_numpy(ch_act14).to(device).unsqueeze(0).expand(n, -1)
                    ae_np = v14_enc[0][3]
                    fg14 = [v14_mod.compute_frag_channel_gate_v14(m_ret[j, :d["F"]], ae_np[j], ch_act14)[0] for j, d in enumerate(gdags)]
                    for m14, wt, (H14, av14, gm14, adj14, ae14), _ in v14_enc:
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            cond_t = m14.encode_condition(aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t)
                            p_one = m14.predict_from_graph_tokens(
                                H14, av14, gm14, adj14, ae14, m_ret_t, ff_t, fv_t, dag_b, dag_s, dag_d, cond_t, ch_t14
                            ).float().cpu().numpy()
                        pred14 = p_one * wt if pred14 is None else pred14 + p_one * wt

                pred12 = predr = fg12 = None
                if v12_models or rrkm_model is not None:
                    _, ch_act12 = v12_mod.get_ion_channel_offsets_v12(ad_s, pol_i)
                    ch_t12 = torch.as_tensor(ch_act12, device=device).unsqueeze(0).expand(n, -1)
                    fg12 = [v12_mod.compute_frag_channel_gate_v12(m_ret[j, :d["F"]], d["el"], ch_act12)[0] for j, d in enumerate(gdags)]
                    if v12_models:
                        for m12 in v12_models:
                            p_one = m12(gb, m_ret_t, ff_t, fv_t, dag_b, dag_s, dag_d, aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t, ch_t12).float().cpu().numpy()
                            pred12 = p_one / len(v12_models) if pred12 is None else pred12 + p_one / len(v12_models)
                    if rrkm_model is not None:
                        predr = rrkm_model(gb, m_ret_t, ff_t, fv_t, dag_b, dag_s, dag_d, aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t, ch_t12).float().cpu().numpy()

                for r in grp:
                    mz = np.asarray(r["ms2_mzs"], dtype=np.float64)
                    it = np.asarray(r["ms2_normalized_intensities"], dtype=np.float64)
                    prec = float(r["precursor_mz"])
                    ws_sp = 1.0
                    for j, d in enumerate(gdags):
                        fn = d["F"]
                        if pred14 is not None:
                            cal_s, raw_s, c10_s, ws = v14_mod.score_forward_v14_tims_cal(
                                mz, it, prec, pol_i, ad_s, d["mass"], fg14[j], pred14[j, :fn, :]
                            )
                            ws_sp = ws
                            u_raw[j] += raw_s
                            w_cal[j] += ws * cal_s
                            w_c10[j] += ws * c10_s
                        if pred12 is not None:
                            v12_sum[j] += float(v12_mod.score_forward_v12_multi_metric(
                                mz, it, prec, pol_i, ad_s, d["mass"], fg12[j], pred12[j, :fn])[0])
                        if predr is not None:
                            rrkm_sum[j] += float(v12_mod.score_forward_v12_multi_metric(
                                mz, it, prec, pol_i, ad_s, d["mass"], fg12[j], predr[j, :fn])[0])
                    wtot += ws_sp
                    nsp += 1
                    if pred12 is not None or predr is not None:
                        nsp12 += 1

            if nsp > 0 and wtot > 0:
                out[mid] = {
                    seq[gi]: (
                        float(w_cal[j] / wtot),
                        float(u_raw[j] / nsp),
                        float(w_c10[j] / wtot),
                        float(v12_sum[j] / nsp12) if nsp12 > 0 else float("nan"),
                        float(rrkm_sum[j] / nsp12) if nsp12 > 0 else float("nan"),
                    )
                    for j, gi in enumerate(good)
                }
            n_done += 1
            if n_done % 40 == 0:
                print(f"Forward DAGs scored {n_done}/{len(target_ids)} in {time.monotonic()-t0:.1f}s", flush=True)
        except Exception as exc:
            print(f"Forward DAG skipped {mid}: {exc}", flush=True)

    del v14_models, v12_models, rrkm_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Forward DAG ensemble finished {len(out)}/{len(target_ids)} molecules in {time.monotonic()-t0:.1f}s", flush=True)
    return out
