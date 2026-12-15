"""Compare observed peaks with spectra predicted by GenFwdDAG V12 and NeuralRRKM."""
from pathlib import Path
import sys
import types

import numpy as np
import torch


def load_predictors(model_dir, kit_dir, device):
    global kit, graph, spectrum
    sys.path[:0] = [str(model_dir), str(kit_dir)]
    import v6_phys_kit as kit
    import ms_gen_fwd_dag_v12 as spectrum
    import ms_neural_rrkm_v1 as kinetics
    path = Path(model_dir, "comb_frag_gnn_kit.py")
    source = path.read_text()
    if sys.version_info < (3, 10):
        for part in ("lo", "hi"):
            expr = f"int(all_{part}[k])"
            source = source.replace(expr + ".bit_count()", f"bin({expr}).count('1')")
    graph = types.ModuleType("comb_frag_gnn_kit")
    graph.__file__ = str(path)
    exec(compile(source, str(path), "exec"), graph.__dict__)
    models = {}
    for label, cls, file in [("dag", spectrum.GenFwdDAGV12, "v12_ep18_best.pt"),
                              ("rrkm", kinetics.NeuralRRKMV1, "rrkm_v1_ep20_best.pt")]:
        state = torch.load(Path(model_dir, file), map_location="cpu", weights_only=True)
        model = cls(state["cfg"])
        model.load_state_dict(state["state_dict"])
        models[label] = model.eval().to(device)
    return models


def graph_inputs(dags, device):
    n = len(dags)
    batch = kit.collate_graphs([d["g"] for d in dags], torch.device(device))
    size = max(d["F"] for d in dags)
    flags = np.zeros((n, size), dtype=bool)
    retained = np.zeros((n, size, int(batch["max_a"])), np.float32)
    features = np.zeros((n, size, 13), np.float32)
    batch_idx, src, dst = [], [], []
    for i, d in enumerate(dags):
        k = d["F"]
        retained[i, :k, :d["na"]] = graph.unpack_mret(d, d["na"])
        features[i, :k] = d["ff13"]
        flags[i, :k] = True
        batch_idx.append(np.full(len(d["dag_src"]), i))
        src.append(d["dag_src"])
        dst.append(d["dag_dst"])
    tensors = [torch.as_tensor(x, device=device) for x in (retained, features, flags)]
    tensors.extend(torch.as_tensor(np.concatenate(x), dtype=torch.long, device=device)
                   for x in (batch_idx, src, dst))
    return (batch, *tensors), retained


@torch.inference_mode()
def predict_candidates(models, seq, scans, device):
    dags = [graph.prepare_comb_dag_mol(s, max_frags=256) for s in seq]
    good = [i for i, d in enumerate(dags) if d is not None]
    values = {k: np.full((len(scans), len(seq), 4), np.nan) for k in models}
    n = len(good)
    if n < 2:
        return values
    dags = [dags[i] for i in good]
    inputs, retained = graph_inputs(dags, device)
    for ix, row in enumerate(scans.itertuples(index=False)):
        adduct = kit.canonical_adduct(row.adduct)
        pol = kit.parse_pol(row.ionization_mode, adduct)
        _, active = spectrum.get_ion_channel_offsets_v12(adduct, pol)
        ce = np.asarray(row.collision_energy_ev, dtype=float).reshape(-1)
        ce = ce[np.isfinite(ce)]
        nums = [ce.mean() if len(ce) else 0, len(ce) > 0, len(ce) > 1, np.ptp(ce) if len(ce) else 0,
                pol, getattr(row, "instrument_type", "") == "timsTOF", row.precursor_mz]
        controls = [torch.full((n,), kit.adduct_to_index(adduct), device=device, dtype=torch.long)]
        controls.extend(torch.full((n,), float(x), device=device, dtype=torch.float32) for x in nums)
        controls.append(torch.as_tensor(active, device=device).expand(n, -1))
        gates = [spectrum.compute_frag_channel_gate_v12(retained[j, :d["F"]], d["el"], active)[0]
                 for j, d in enumerate(dags)]
        for name, model in models.items():
            preds = model(*inputs, *controls).cpu().numpy()
            for j, d in enumerate(dags):
                values[name][ix, good[j]] = spectrum.score_forward_v12_multi_metric(
                    np.asarray(row.ms2_mzs), np.asarray(row.ms2_normalized_intensities),
                    row.precursor_mz, pol, adduct, d["mass"], gates[j], preds[j, :d["F"]])
    return values
