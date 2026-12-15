"""Combine a spectrum model vote with corroboration from observed fragment peaks."""
import numpy as np


def consensus_order(neural, per_model, fragment, bonus=0.5, logarithmic=False):
    """Only reward a challenger for matched fragments when most predictors also prefer it."""
    positions = np.arange(len(neural))
    if len(positions) < 2:
        return positions
    support = (per_model > per_model[:1]).mean(axis=1)
    lead_delta = neural - neural[0]
    reinforced = (support >= 2 / 3) & (lead_delta > 0)
    reward = bonus * np.where(reinforced, np.clip(fragment - fragment[0], 0, 2), 0)
    if logarithmic:
        score = -np.log1p(positions) + .5 * (lead_delta + reward)
    else:
        score = 1 / (4 + positions) + .05 * (lead_delta + reward)
    order = np.argsort(-score, kind="stable")
    if order[0] != 0 and not reinforced[order[0]]:
        order = np.r_[0, order[order != 0]]
    return order


def original_positions(current, earlier):
    """Recover early ranks, preserving the slots of newly inserted structures."""
    before = {s: i for i, s in enumerate(earlier)}
    movable = [i for i, s in enumerate(current) if s in before]
    result = np.arange(len(current))
    result[movable] = sorted(movable, key=lambda i: before[current[i]])
    return result


def rank_once(votes, spectra, previous, spectrum_groups, match_score,
              diagnostic=None, logarithmic=True):
    predictions = {}
    for mid, scans in spectra.groupby("molecule_id", sort=False):
        mid = str(mid)
        if mid not in votes:
            continue
        seq, score, columns = votes[mid]
        ix = original_positions(seq, previous.get(mid, seq))
        groups = spectrum_groups(scans)
        if diagnostic is None:
            fragment = np.asarray([match_score(seq[i], groups) for i in ix])
            fragment = (fragment - fragment.mean()) / max(.06, fragment.std())
        else:
            fragment = diagnostic([seq[i] for i in ix], groups)[1]
        order = consensus_order(score[ix], columns[ix], fragment, bonus=.5, logarithmic=logarithmic)
        predictions[mid] = [seq[ix[i]] for i in order]
    return predictions
