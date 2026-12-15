"""Check the top retrieval result against the pre-expansion spectral scores."""
import numpy as np


def agreed_retrieval(seq, votes, proposals, key_of, error, tail=True):
    if len(proposals) < 2:
        return seq
    first = proposals[0]
    x,n,f = (float(first[s]) for s in ("x1_z","np4_z","fragments_z"))
    if min(x,n) < 1. or f <= 0.:
        return seq
    item = first["smiles"]
    if not error(item) <= 3.:
        return seq
    key = key_of(item)
    if not key or key_of(seq[0]) == key:
        return seq
    gap = next((float(first["hybrid"])-float(r["hybrid"]) for r in proposals[1:]
                if key_of(r["smiles"]) != key), 0.)
    original,signal,models = votes
    if signal is None or models is None:
        return seq
    indices = {key_of(s):j for j,s in reversed(list(enumerate(original)))}
    a,b = indices.get(key),indices.get(key_of(seq[0]))
    if a is None or b is None:
        return seq
    advantage = signal[a] - signal[b]
    majority = float(np.mean(models[a] > models[b]))
    if gap >= .5 and advantage > 0. and majority >= .5:
        place = 0
    elif tail and advantage > 0. and majority >= .5:
        place = 1
    elif tail and gap >= .5 and majority >= 1./3:
        place = 2
    else:
        return seq
    prior = next((i for i,s in enumerate(seq) if key_of(s)==key),len(seq))
    if prior<=place:
        return seq
    out = list(seq)
    out.insert(place,out.pop(prior) if prior<len(out) else original[a])
    return out[:25]
