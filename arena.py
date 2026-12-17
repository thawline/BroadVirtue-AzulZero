"""Offline, seat-rotated evaluation. All baselines see the same public tensor."""
import math
import numpy as np
import torch
from agent import local_features, baseline, FORMAT
from ceramic_rl import Episode
from rollout import shares, batch

RIVALS = ("random", "greedy", "builder", "defender")
SUITE = FORMAT + "-arena1"
SEED = 1_700_000_000


def heuristic(x, legal, name):
    if name == "random":
        return torch.zeros_like(legal, dtype=x.dtype).masked_fill(~legal, -1.e9)
    if name == "greedy":
        return baseline(x, legal)
    if name not in RIVALS:
        raise ValueError(name)
    panels = x[:,64:].reshape(-1,4,54)
    wall = panels[:,0,:25].reshape(-1,5,5)
    # Columns of each row indexed by colour. Coordinates are zero-based.
    axis = torch.arange(5,device=x.device)
    col = (axis[:,None]+axis[None,:]) % 5
    row = axis[None,:].expand(5,5)
    pad = torch.nn.functional.pad(wall,(1,1,1,1))
    adj = (pad[:,row,col+1]+pad[:,row+2,col+1]+
           pad[:,row+1,col]+pad[:,row+1,col+2])
    bonus = (1.0*(wall.sum(2)[:,row] == 4) + 3.5*(wall.sum(1)[:,col] == 4)
             + 4.5*(wall[:,row,col].sum(-1,keepdim=True) == 4))
    shape = torch.nn.functional.pad(adj+bonus,(1,0))[:,None,:,:]
    count, overflow, exact, discard, token = local_features(x).reshape(-1,10,5,6,5).unbind(-1)
    score = .85*count - 2.65*overflow + 1.65*exact - discard - .6*token
    score = score + shape*(.25+.8*exact+.45*(overflow>0))
    if name == "defender":
        # Prefer denying a scarce colour that would finish a rival's pending line.
        pending = (panels[:,1:,25:50].reshape(-1,3,5,5)*5).round()
        missing = (axis+1)[None,None,:,None]-pending
        demand = torch.where(pending>0,1./missing.clamp_min(1),0.)*(missing>0)
        threat = demand.sum(2).amax(1)[:,None,:,None]
        supply = count.sum(1,keepdim=True).clamp_min(1.)
        score = score + 2.2*threat*count/supply
    return score.flatten(1).masked_fill(~legal,-1.e9)


def elo(pairwise, n):
    # Each game contributes the fraction of opponents outranked. Add one
    # balanced pseudo-game to prevent infinities in a sweep. Greedy = 1500.
    group = np.asarray(pairwise, dtype=float).reshape(-1,n).mean(axis=1)
    def rating(p):
        q = (p*len(group)+.5)/(len(group)+1)
        return round(1500+400*math.log10(q/(1-q)),1)
    p = group.mean()
    interval = None
    if len(group) >= 8:
        # Bootstrap whole seating rotations, not individual opponents.
        samples = np.random.default_rng(49).choice(group,(2000,len(group))).mean(axis=1)
        interval = [rating(v) for v in np.quantile(samples,[.025,.975])]
    return dict(elo=rating(p), interval=interval, pairwise=float(p))


@torch.inference_mode()
def evaluate(model, n, seeds, opponent, device):
    seeds = list(seeds)
    envs = [Episode(n, seed) for seed in seeds for _ in range(n)]
    if not envs:
        raise ValueError("empty evaluation")
    active = list(range(len(envs)))
    # A random quantile for every original seat rotation and ply. One game
    # ending earlier never changes tie breaking in other games.
    rng = np.random.default_rng(81200+n)
    while active:
        x, legal = batch([envs[i] for i in active], device)
        mine = torch.tensor([envs[i].actor == i%n for i in active], device=device)
        other = heuristic(x, legal, opponent)
        ties = other.eq(other.amax(1,keepdim=True)).int()
        q = torch.as_tensor(rng.random(len(envs))[active],device=device)
        kth = (q*ties.sum(1)).long()
        reference = (ties.cumsum(1)>kth[:,None]).int().argmax(1)
        acts = torch.where(mine, model(x, legal)[0].argmax(1), reference)
        active = [i for i,a in zip(active,acts.tolist()) if not envs[i].step(a)]
    results = [e.result() for e in envs]
    if not all(any(lines for _, lines in r) for r in results):
        raise RuntimeError("invalid evaluation terminal")
    wins, pair, scores = [], [], []
    for i, result in enumerate(results):
        seat = i%n
        wins.append(float(shares(result)[seat]))
        scores.append(result[seat][0])
        pair.append(sum((result[seat]>s) + .5*(result[seat]==s)
                        for j,s in enumerate(result) if j!=seat)/(n-1))
    row = dict(players=n, baseline=opponent, games=len(results),
               share=float(np.mean(wins)), avg_score=float(np.mean(scores)),
               by_seat=np.asarray(wins).reshape(-1,n).mean(0).tolist())
    if opponent == "greedy":
        row.update(elo(pair,n))
    return row
