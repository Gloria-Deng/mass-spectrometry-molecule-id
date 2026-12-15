"""Calibrate signed mass residuals using the precursor measurements within each batch."""
import math
from functools import lru_cache
from statistics import median

ION_DELTA = {
    "[M+H]+": 1.007276467, "[M-H]-": -1.007276467, "[M+NH4]+": 18.03382555,
    "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201, "[M+HCOO]-": 44.998201, "[M-H2O+H]+": -17.003288217,
    "[M-2H2O+H]+": -35.013852901, "[M-H2O-H]-": -19.017841151,
}


@lru_cache(maxsize=20000)
def uncharged_mass(s):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mol = Chem.MolFromSmiles(s)
    if mol is None or Chem.GetFormalCharge(mol) != 0 or "." in s:
        return math.nan
    return rdMolDescriptors.CalcExactMolWt(mol)


def signed_error(observations, mass):
    errors = [(mz - mass - ION_DELTA[ion]) * 1e6 / mz
              for ion,mz in observations if ion in ION_DELTA and mz > 0]
    return median(errors) if errors else math.nan


def batch_center(leaders, observations, mass=uncharged_mass):
    residuals = [signed_error(observations[m], mass(s)) for m,s in leaders.items()
                 if m in observations and s]
    close = [e for e in residuals if abs(e) <= 7.]
    return median(close) if len(close) >= 12 else 1.


def mass_distances(seq, observations, center, mass=uncharged_mass):
    return [abs(signed_error(observations, mass(s)) - center) for s in seq]


def mass_rank(seq, distance, keep=1, tolerance=3., width=2.5, cap=2.5):
    """Downweight implausible formulas without dropping any candidate."""
    def cost(i):
        z = max(0., distance[i] - tolerance) / width
        return math.log(i + 1.) + min(cap, .5 * z * z)
    return list(seq[:keep]) + [seq[i] for i in sorted(range(keep, len(seq)), key=cost)]


def calibrated_order(seq, distance):
    """Change a leader only for a large discrepancy and a close top-five replacement."""
    result = mass_rank(seq, distance, keep=1, tolerance=2.)
    if distance[0] >= 7.:
        for j in range(1,min(5,len(seq))):
            if distance[j] <= 3.:
                result.remove(seq[j])
                result.insert(0,seq[j])
                break
    return result
