"""Collect synchronous batches of independent, seeded Ceramic episodes."""
import numpy as np
import torch
import ceramic_rl
from ceramic_rl import Episode
from agent import NATIVE_FORMAT

if getattr(ceramic_rl, "format", None) != NATIVE_FORMAT:
    raise RuntimeError("Rebuild with python build_native.py")


def shares(result, actor=0):
    """Tournament points in relative seat order, splitting unresolved ties."""
    best = max(result)
    n = len(result)
    y = np.zeros(4, dtype=np.float32)
    for i, score in enumerate(result):
        if score == best:
            y[(i - actor) % n] = 1
    return y / y.sum()


def batch(envs, device):
    x, legal = zip(*(e.observation() for e in envs))
    return (torch.from_numpy(np.stack(x)).to(device),
            torch.from_numpy(np.stack(legal)).to(device))


@torch.no_grad()
def collect(model, modes, games, seed, device):
    """Terminal Monte Carlo returns, with no two-player sign inversion."""
    sizes = [n for n in modes for _ in range(games)]
    envs = [Episode(n, seed+i) for i, n in enumerate(sizes)]
    active = list(range(len(envs)))
    finals = [None] * len(envs)
    steps, actors, ids = [], [], []
    while active:
        current = [envs[i] for i in active]
        x, legal = batch(current, device)
        logits, values = model(x, legal)
        logp = logits.log_softmax(-1)
        action = torch.multinomial(logp.exp(), 1)
        steps.append((x, legal, action[:, 0], logp.gather(1, action)[:, 0],
                      values.softmax(-1)[:, 0]))
        ids.extend(active)
        actors.extend(e.actor for e in current)
        ongoing = []
        for i, move in zip(active, action[:, 0].tolist()):
            if envs[i].step(move):
                result = envs[i].result()
                if not any(lines for _, lines in result):
                    raise RuntimeError("invalid terminal without any complete row")
                finals[i] = result
            else:
                ongoing.append(i)
        active = ongoing
    targets = np.stack([shares(finals[i], a) for i, a in zip(ids, actors)])
    out = tuple(torch.cat(col) for col in zip(*steps))
    counters = {}
    for n in modes:
        rows = [e.counters for size, e in zip(sizes, envs) if size == n]
        counters[str(n)] = dict(zip(("refills", "missing_colour", "partial"),
                                    np.sum(rows, axis=0).tolist()))
    return out + (torch.from_numpy(targets).to(device),), counters
