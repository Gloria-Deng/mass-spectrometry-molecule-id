"""Compare rank support in two spectral model families with the incoming retrieval order."""
import numpy as np


def family_signals(members):
    def centered(v):
        return (v - np.mean(v,axis=0)) / np.maximum(np.std(v,axis=0),1.e-6)
    z = centered(np.nan_to_num(np.asarray(members,dtype=float)))
    cut = 8 if z.shape[1] > 8 else z.shape[1]//2
    if cut == 0:
        return np.zeros((len(z),2))
    return centered(np.column_stack((z[:,:cut].mean(1),z[:,cut:].mean(1))))


def family_comparison(stages):
    position = np.arange(1,len(stages)+1)
    order = np.argsort(np.argsort(-stages,axis=0,kind="stable"),axis=0,kind="stable") + 1
    joint = (1./(10+position))+(1./(10+order)).sum(1)
    margin = (stages-stages[0]).min(1)
    mean = stages.mean(axis=1)
    log_odds = mean - mean[0] - np.log(position)
    return order, joint, margin, log_odds


def consensus_pick(steps, rule):
    order,joint,margin,advantage=family_comparison(steps)
    if rule=="odds":
        return int(np.argmax(advantage))
    if rule=="fusion":
        return int(np.argmax(joint))
    if rule=="margin":
        return int(np.argmax(np.where(margin>=.5,advantage,0.)))
    if rule=="weak":
        return int(np.argmax(joint)) if np.min(order[0])>3 else 0
    win=int(np.argmax(joint))
    if win and margin[win]>.5 and np.max(order[win])<=3:
        if rule=="agree" or np.min(order[0])>=3:
            return win
    return 0
