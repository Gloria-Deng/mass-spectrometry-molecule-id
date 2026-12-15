"""Apply the final comparison only to queries eligible for spectral scoring."""
from pathlib import Path
import pandas as pd


def finish_notebook(root, comp, votes, proposals_by_id, variant, initial=None, references=None):
    output = Path(root) / "submission.csv"
    table = pd.read_csv(output, dtype=str, keep_default_na=False)
    inputs = pd.read_parquet(Path(comp) / "test.parquet", columns=["molecule_id","adduct","precursor_mz"])
    scans = {str(mid):list(zip(g.adduct,g.precursor_mz)) for mid,g in inputs.groupby("molecule_id")}
    before = {r.molecule_id:r.smiles.split(";") for r in table.itertuples()}
    center = batch_center({m:a[0] for m,a in before.items()},scans)
    paired = variant in ("f4-paired","f5-bonds")
    if paired:
        groups = {str(m):g for m,g in pd.read_parquet(Path(comp)/"test.parquet").groupby("molecule_id")}
    if variant == "f5-bonds":
        supported = set(votes)
        # Also compute bond scores on the processed reference matches in a short public preview.
        if not supported and (Path(root)/"frozen_candidate_evidence.parquet").exists():
            chem_table = pd.read_parquet(Path(root)/"frozen_candidate_evidence.parquet",columns=["molecule_id","processed"])
            supported.update(chem_table.loc[chem_table.processed,"molecule_id"].astype(str))
        chemistry = cleavage_comparison(INPUT,comp,before,supported)
        print("Scored chemical fragmentation for",len(chemistry),"molecules",flush=True)
    revised = {}
    for mid,values in votes.items():
        if mid not in scans or mid not in before:
            continue
        seq = before[mid]
        def residual(s):
            return abs(signed_error(scans[mid],uncharged_mass(s))-center)
        proposed = proposals_by_id.get(mid,[])
        if initial is not None:
            seq = reserve_order(seq,initial[mid],proposed,identity,residual)
        errors = mass_distances(seq,scans[mid],center)
        if variant == "f3-reserve":
            result = mass_rank(seq,errors,keep=1,tolerance=2.)
        else:
            result = calibrated_order(seq,errors)
        unchanged = result[0]
        measured = references.get(mid,[]) if references is not None else []
        backed = variant=="f5-bonds" and supports_first(unchanged,measured,identity,residual)
        if variant in ("f2-concord","f5-bonds") and not backed:
            result = agreed_retrieval(result,values,proposed,identity,residual,tail=False)
        if references is not None:
            result = reference_order(result,measured,values,identity,residual,
                                     allow_first=variant!="f3-reserve" and result[0]==unchanged)
        if paired and not backed:
            fit = score_formulas(before[mid],groups[mid])
            if variant=="f4-paired":
                result = paired_leader(elemental_tail(result,fit),values,fit,residual)
            else:
                result = paired_leader(result,values,fit,residual,chemistry.get(mid,{}))
        revised[mid] = result
    table["smiles"] = [";".join(revised.get(m,before[m])) for m in table.molecule_id]
    table.to_csv(output,index=False)
    print(variant,"eligible",len(revised),"ppm",round(center,3),
          "reordered",sum(before[m]!=seq for m,seq in revised.items()),
          "changed first",sum(before[m][0]!=seq[0] for m,seq in revised.items()),flush=True)
