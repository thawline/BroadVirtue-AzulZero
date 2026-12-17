"""Batched, fixed-weight inference over native multi-player PUCT trees."""
from pathlib import Path
import time
import numpy as np
import torch

from agent import Agent, FORMAT, NATIVE_FORMAT
import ceramic_rl as native

if native.format != NATIVE_FORMAT or not hasattr(native,"search_many"):
    raise RuntimeError("Rebuild the local extension with build_native.py")


class Engine:
    """Keep weights frozen for the lifetime of the tree. Policy is masked by Agent."""
    def __init__(self, checkpoint, device="cpu", width=8, cpuct=1.35):
        if not 1 <= width <= 64 or not (0 < cpuct < 100):
            raise ValueError("invalid leaf batch or cpuct")
        pack = torch.load(Path(checkpoint), weights_only=True, map_location="cpu")
        if pack["format"] != FORMAT:
            raise ValueError("incompatible checkpoint")
        self.model = Agent()
        self.model.load_state_dict(pack["model"])
        self.model.requires_grad_(False).eval().to(device)
        self.device, self.width, self.cpuct = device, width, cpuct
        self.positions = self.calls = 0

    @torch.inference_mode()
    def infer(self, x, legal):
        self.calls += 1
        self.positions += len(x)
        p,v = self.model(torch.from_numpy(x).to(self.device),torch.from_numpy(legal).to(self.device))
        return torch.cat((p.softmax(-1),v.softmax(-1)),1).cpu().numpy()

    @torch.inference_mode()
    def analyze(self, trees, budget):
        """One new simulation budget per tree. A zero budget always selects by prior."""
        return native.search_many(trees,budget,self.infer,self.width,self.cpuct)


class Metrics:
    def __init__(self):
        self.moves = self.changed = self.seconds = self.calls = self.positions = 0
        self.counts = {k:0 for k in ("expanded","terminals","draws","chance","depth_sum","reuse")}
        self.deepest = 0

    def batch(self, engine, envs, trees, budget):
        before = time.perf_counter()
        calls,positions = engine.calls, engine.positions
        if budget:
            result = engine.analyze(trees,budget)
            moves = [r["move"] for r in result]
            for r in result:
                self.changed += int(r["move"] != np.argmax(r["prior"]))
                self.deepest = max(self.deepest,r["max_depth"])
                for k in self.counts:
                    self.counts[k] += r[k]
        else:
            x,legal = zip(*(e.observation() for e in envs))
            moves = engine.infer(np.stack(x),np.stack(legal))[:,:300].argmax(1).tolist()
        self.moves += len(moves)
        self.seconds += time.perf_counter()-before
        self.calls += engine.calls-calls
        self.positions += engine.positions-positions
        return moves

    def summary(self):
        sims = self.counts["expanded"] + self.counts["terminals"]
        return dict(**self.counts, moves=self.moves, simulations=sims,
                    seconds=round(self.seconds,4), deepest=self.deepest,
                    mean_depth=round(self.counts["depth_sum"]/max(1,sims),2),
                    changed=self.changed, network_calls=self.calls, network_positions=self.positions,
                    avg_batch=round(self.positions/max(1,self.calls),1),
                    amortized_ms=round(1000*self.seconds/max(1,self.moves),3),
                    simulations_s=round(sims/max(.000001,self.seconds)))
