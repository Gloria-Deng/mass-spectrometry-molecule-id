"""Reconsider displaced candidates against mass-inconsistent structures before truncation."""


def reserve_order(seq, original_order, proposals, key_of, error):
    combined = list(seq)
    taken = {key_of(s) for s in seq}
    for smi in original_order:
        tag = key_of(smi)
        if tag and tag not in taken:
            combined.append(smi)
            taken.add(tag)
    for row in proposals:
        if float(row["x1_z"]) <= 0 or float(row["np4_z"]) <= 0:
            continue
        smi = row["smiles"]
        tag = key_of(smi)
        if tag and tag not in taken and error(smi) <= 4.:
            combined.append(smi)
            taken.add(tag)
    retain = list(seq)
    replace = [i for i in range(len(seq)-1,4,-1) if error(seq[i]) >= 7.]
    for smi in combined[len(seq):]:
        if len(retain)>=25 and not replace:
            break
        if not error(smi) <= 3.:
            continue
        if len(retain)>=25:
            retain.pop(replace.pop(0))
        retain.append(smi)
    return retain


def reference_order(seq, proposals, votes, key_of, error, allow_first=True):
    """Prefer a measured spectral match only when an alternative is clearly weaker."""
    if not proposals:
        return seq
    value,key,smi,sim,hits,second = proposals[0]
    gap = value - (proposals[1][0] if len(proposals)>1 else .58)
    if gap < .06 or sim < .75 or hits < 6 or not error(smi) <= 4.:
        return seq
    pos = next((i for i,s in enumerate(seq) if key_of(s)==key),len(seq))
    if pos == 0:
        return seq
    old,z,models = votes
    raw = {key_of(s):j for j,s in enumerate(old)}
    x,y = raw.get(key),raw.get(key_of(seq[0]))
    place = 1 if sim >= .85 and hits >= 8 else 4
    if x is not None and y is not None and z is not None and models is not None:
        approved = (models[x] > models[y]).mean()
        if allow_first and second >= .78 and gap >= .10 and sim >= .89 and hits >= 10:
            if z[x] > z[y] and approved >= .5:
                place = 0
        if z[x] < z[y] - 1. and approved < .25:
            place = max(place,4)
    if pos <= place:
        return seq
    result = list(seq)
    if pos < len(seq):
        smi = result.pop(pos)
    result.insert(place,smi)
    return result[:25]


def supports_first(first, proposals, key_of, error):
    if not proposals:
        return False
    value,key,smi,sim,hits,_ = proposals[0]
    gap = value - (proposals[1][0] if len(proposals)>1 else .58)
    return (key_of(first)==key and gap>=.06 and sim>=.85 and hits>=8 and error(smi)<=4.)
