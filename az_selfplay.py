"""AlphaZero-style targets for the local offline simulator."""
import numpy as np
import torch
from rollout import shares
from search import native


def visit_target(counts, legal, budget):
    counts = np.asarray(counts)
    if (counts.shape != legal.shape or not np.issubdtype(counts.dtype,np.integer)
            or not 0<budget<=np.iinfo(np.int16).max or counts.sum()!=budget or np.any(counts<0)
            or counts[~legal].any()):
        raise ValueError("invalid tree visits")
    return counts.astype(np.int16)


def choose(counts, round_no, rng):
    # Temperature affects the played move, not the raw visit target.
    mass = counts.astype(np.float64)
    if round_no > 2:
        mass **= 4
    return int(rng.choice(len(mass), p=mass/mass.sum()))


def outcome(result, actor, rounds_left):
    if not any(lines for _,lines in result):
        raise ValueError("unfinished game")
    points = np.roll(np.array([p for p,_ in result],dtype=np.float64),-actor)
    margin = np.zeros(4,dtype=np.float32)
    margin[:len(points)] = np.tanh((points-points.mean())/20)
    return shares(result,actor),margin,min(rounds_left/8,1.)


def search_step(engine, envs, budget, noise, training, rng, tree_rng):
    # Each fresh root starts at zero visits. This ensures one clean root-only
    # noise injection, fixed target budgets, and no inherited stale priors.
    trees=[native.SearchTree(e,int(tree_rng.integers(0,2**31))) for e in envs]
    first=True
    def evaluate(x,legal):
        nonlocal first
        prediction=engine.infer(x,legal)
        if first:
            first=False
            if len(x)!=len(envs):
                raise RuntimeError("unexpected native root batch")
            if noise:
                for i,use_noise in enumerate(training):
                    if not use_noise:
                        continue
                    ids=np.flatnonzero(legal[i])
                    perturb=rng.dirichlet(np.full(len(ids),10./len(ids)))
                    prediction[i,ids]=(1-noise)*prediction[i,ids]+noise*perturb
        return prediction
    return native.search_many(trees,budget,evaluate,engine.width,engine.cpuct)


def pack(rows):
    return {key:torch.from_numpy(np.stack(values)) for key,values in
            zip(("x","legal","visits","winner","margin","rounds"),zip(*rows))}


def collect(engine,cfg,iteration,progress=None):
    """Unseen deal seeds and independent exploration streams for every iteration."""
    streams=np.random.SeedSequence([cfg.seed,iteration]).spawn(4)
    noise_rng,play_rng,tree_rng,schedule=[np.random.default_rng(s) for s in streams]
    modes=list(cfg.players)
    size=cfg.games+cfg.holdout
    # Non-overlapping ranges for self-play, held-out games, and match play.
    offset=(cfg.seed+iteration*997)%450_000_000
    seats=[n for n in modes for _ in range(size)]
    train=[i%size<cfg.games for i in range(len(seats))]
    deals=[offset+i+(0 if train[i] else 500_000_000) for i in range(len(seats))]
    envs=[native.Episode(n,seed) for n,seed in zip(seats,deals)]
    trajectories=[[] for e in envs]
    active=list(range(len(envs)))
    stats=dict(simulations=0,positions=0,deep=0,draws=0,decided=0)
    ply=0
    while active:
        if ply%cfg.full_every==0:
            deep_step=int(schedule.integers(cfg.full_every))
        deep = ply%cfg.full_every==deep_step
        budget = cfg.heavy if deep else cfg.sims
        reports=search_step(engine,[envs[i] for i in active],budget,cfg.noise,
                            [train[i] for i in active],noise_rng,tree_rng)
        pending=[]
        for i,r in zip(active,reports,strict=True):
            e=envs[i]
            x,m=e.observation()
            if r["reuse"] or r["actor"]!=e.actor:
                raise RuntimeError("misaligned root")
            count=visit_target(r["visits"],m,budget)
            trajectories[i].append((x,m,count,e.actor,e.round_number))
            move=choose(count,e.round_number,play_rng) if train[i] else r["move"]
            stats["simulations"]+=budget
            stats["positions"]+=1
            stats["deep"]+=int(deep)
            stats["draws"]+=r["draws"]
            stats["decided"]+=r["terminals"]
            if not e.step(move):
                pending.append(i)
        active=pending
        ply+=1
        if progress and (ply%12==0 or not active):
            progress(ply,len(envs)-len(active),len(envs),stats.copy())
    split=[{n:[] for n in modes} for _ in range(2)]
    for i,e in enumerate(envs):
        result=e.result()
        dest=split[int(not train[i])][seats[i]]
        for x,m,count,actor,round_no in trajectories[i]:
            dest.append((x,m,count,*outcome(result,actor,e.round_number-round_no)))
    stats.update(deal_offset=offset,train_games=sum(train),validation_games=len(envs)-sum(train))
    fresh,held_out=({n:pack(rows) for n,rows in bucket.items()} for bucket in split)
    return fresh,held_out,stats


class Replay:
    """CPU FIFO of recent positions. Each player count gets its own capacity."""
    def __init__(self, capacity, data=None):
        self.capacity=capacity
        self.data=data or {}

    def append(self, by_mode):
        for n,new in by_mode.items():
            prev=self.data.get(n)
            combined={}
            for k,t in new.items():
                x=torch.cat((prev[k],t)) if prev else t
                # A clone releases the removed prefix in memory and on disk.
                combined[k]=x[-self.capacity:].clone() if len(x)>self.capacity else x
            self.data[n]=combined

    def sizes(self):
        return {str(n):len(rows["x"]) for n,rows in self.data.items()}

    def sample(self, per_mode, generator):
        chunks=[]
        for n in sorted(self.data):
            rows=self.data[n]
            idx=torch.randint(len(rows["x"]),(per_mode,),generator=generator)
            chunks.append({k:v.index_select(0,idx) for k,v in rows.items()})
        return {k:torch.cat([b[k] for b in chunks]) for k in chunks[0]}
