"""Carry promising candidates from a larger structure library into the ranked list."""


def extend_list(current, retrieved, identity, slots=None):
    present = {identity(s) for s in current}
    result = list(current)
    inserted = 0
    for rank, row in enumerate(retrieved, 1):
        if slots == ():
            break
        smi = row["smiles"]
        key = identity(smi)
        if not key or key in present:
            continue
        x, n, f = (float(row[k]) for k in ("x1_z", "np4_z", "fragments_z"))
        if slots is None:
            pos = 5 + rank + inserted if min(x, n, f) > 0 else 10 + rank + inserted
            if len(result) >= 25 and (pos > 25 or max(x, n) <= 0):
                continue
            if len(result) < 25:
                pos = len(result) + 1
        else:
            if max(x, n) <= 0:
                continue
            pos, slots = slots[0], slots[1:]
        result.insert(pos - 1, smi)
        present.add(key)
        inserted += 1
    return result[:25]
