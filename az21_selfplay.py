"""V2.1 self-play. Interleave long searches with new roots on the same device."""
from dataclasses import dataclass,field
import numpy as np
from search import native
from az_selfplay import choose,visit_target,outcome
from tile_forecast import target_after_deal
import torch


def threats(x):
    """Public warning signals for allocating extra visits, not prescribed moves."""
    panels=x[64:].reshape(4,54)
    wall=panels[:,:25].reshape(4,5,5)
    lines=np.rint(panels[:,25:50].reshape(4,5,5)*5).astype(int)
    sources=np.rint(x[:50].reshape(10,5)*4).astype(int)
    largest=sources.max(0)
    total=sources.sum(0)
    need=np.arange(1,6)[:,None]-lines[1:]
    contested=(lines[1:]>0)&(need>0)&(largest>=need)&(total-largest<need)
    end=False
    for seat,row in zip(*np.where(wall.sum(2)==4)):
        colour=(int(wall[seat,row].argmin())-row)%5
        if lines[seat,row,colour]+largest[colour]>=row+1:
            end=True
            break
    return bool(contested.any()),end


@dataclass
class Board:
    n:int
    env:object
    train:bool
    old:int
    rows:list=field(default_factory=list)
    tree:object=None
    spent:int=0
    budget:int=0
    tactical:str=""
    blocks:int=0
    endings:int=0
    ply:int=0
    deep_at:int=0
    x:object=None
    mask:object=None


def prepare(b,cfg,rng,tree_rng):
    b.x,b.mask=b.env.observation()
    if b.ply%cfg.full_every==0:
        b.deep_at=int(rng.integers(cfg.full_every))
    b.budget=cfg.heavy if b.ply%cfg.full_every==b.deep_at else cfg.sims
    b.tactical=""
    if b.blocks<cfg.block_cap or b.endings<cfg.end_cap:
        block,end=threats(b.x)
        if end and b.endings<cfg.end_cap:
            b.budget=cfg.end_sims
            b.tactical="end"
            b.endings+=1
        elif block and b.blocks<cfg.block_cap:
            b.budget=cfg.block_sims
            b.tactical="block"
            b.blocks+=1
    b.tree=native.SearchTree(b.env,int(tree_rng.integers(0,2**31)))
    b.spent=0


def wave(engine,boards,cfg,rng):
    fresh=[b for b in boards if not b.spent]
    initial=bool(fresh)
    def infer(x,legal):
        nonlocal initial
        result=engine.infer(x,legal)
        if initial:
            initial=False
            if len(x)!=len(fresh):
                raise RuntimeError("incorrect new-root batch")
            if cfg.noise:
                for i,b in enumerate(fresh):
                    if b.train:
                        ids=np.flatnonzero(legal[i])
                        noise=rng.dirichlet(np.full(len(ids),10./len(ids)))
                        result[i,ids]=result[i,ids]*(1-cfg.noise)+noise*cfg.noise
        return result
    return native.search_many([b.tree for b in boards],cfg.sims,infer,engine.width,engine.cpuct)


def advance(b,move,visits,stats):
    # Retain all moves for next-actor and deal labels. Only student decisions
    # supply policy/value targets. History seats never supply a policy target.
    b.rows.append((b.x,b.mask,visits,b.env.actor,b.env.round_number,move,bool(b.tactical)))
    b.ply+=1
    b.tree=None
    b.spent=0
    stats["positions"]+=1
    if visits is None:
        stats["old_moves"]+=1
    else:
        stats["deep"]+=int(b.budget>stats["base_budget"])
        if b.tactical:
            stats[b.tactical]+=1
    return b.env.step(move)


def account(stats,r,budget):
    stats["simulations"]+=budget
    stats["draws"]+=r["draws"]
    stats["decided"]+=r["terminals"]
    stats["chance"]+=r["chance"]
    stats["max_depth"]=max(stats["max_depth"],r["max_depth"])


def labels(b,stats):
    result=b.env.result()
    supply={}
    for prev,nxt in zip(b.rows,b.rows[1:]):
        if prev[4]!=nxt[4]:
            distribution,refill=target_after_deal(prev[0],nxt[0])
            supply[prev[4]]=distribution
            stats["new_rounds"]+=1
            stats["refills"]+=int(refill)
    for i,(x,m,visits,actor,round_no,_,critical) in enumerate(b.rows):
        if visits is None:
            continue
        reply=np.zeros(5,np.float32)
        if i+1<len(b.rows) and b.rows[i+1][4]==round_no:
            reply[b.rows[i+1][5]//6%5]=1.
        yield (x,m,visits,*outcome(result,actor,b.env.round_number-round_no),
               supply.get(round_no,np.zeros(5,np.float32)),reply,critical)


def pack(rows):
    keys=("x","legal","visits","winner","margin","rounds","supply","reply","critical")
    return {key:torch.from_numpy(np.stack(values)) for key,values in zip(keys,zip(*rows),strict=True)}


def collect21(engine,history,cfg,it,progress=None):
    streams=np.random.SeedSequence([cfg.seed,it,21]).spawn(5)
    noise,play,tree_rng,schedule,archive_rng=[np.random.default_rng(g) for g in streams]
    offset=(cfg.seed+it*997)%450_000_000
    boards=[]
    for k,n in enumerate(cfg.players):
        size=cfg.games+int(k==(it-1)%len(cfg.players))
        for j in range(size+cfg.holdout):
            train=j<size
            old=(j+it)%n if train and j<size//4 else -1
            seed=offset+len(boards)+(0 if train else 500_000_000)
            boards.append(Board(n,native.Episode(n,seed),train,old))
    active=list(boards)
    stats=dict(positions=0,simulations=0,draws=0,decided=0,chance=0,deep=0,block=0,
               end=0,old_moves=0,base_budget=cfg.sims,max_depth=0,refills=0,new_rounds=0,
               mixed=sum(b.old>=0 for b in boards),deal_offset=offset,
               train_games=sum(b.train for b in boards),validation_games=sum(not b.train for b in boards))
    tick=0
    while active:
        live,old=[],[]
        for b in active:
            if b.env.actor==b.old:
                old.append(b)
            else:
                if b.tree is None:
                    prepare(b,cfg,schedule,tree_rng)
                live.append(b)
        pending=[]
        if live:
            for b,r in zip(live,wave(engine,live,cfg,noise),strict=True):
                if r["actor"]!=b.env.actor or r["reuse"]!=b.spent:
                    raise RuntimeError("stale root")
                account(stats,r,cfg.sims)
                b.spent+=cfg.sims
                if b.spent<b.budget:
                    pending.append(b)
                    continue
                visits=visit_target(r["visits"],b.mask,b.budget)
                move=(choose(visits,b.env.round_number,play)
                      if b.train and b.tactical!="end" else r["move"])
                if not advance(b,move,visits,stats):
                    pending.append(b)
        if old:
            trees=[native.SearchTree(b.env,int(archive_rng.integers(0,2**31))) for b in old]
            for b,r in zip(old,history.analyze(trees,cfg.old_sims),strict=True):
                b.x,b.mask=b.env.observation()
                b.tactical=""
                account(stats,r,cfg.old_sims)
                if not advance(b,r["move"],None,stats):
                    pending.append(b)
        active=pending
        tick+=1
        if progress and (tick%10==0 or not active):
            progress(tick,len(boards)-len(active),len(boards),stats.copy())
    split=[{n:[] for n in cfg.players} for _ in range(2)]
    for b in boards:
        split[int(not b.train)][b.n].extend(labels(b,stats))
    fresh,holdout=({n:pack(rows) for n,rows in bucket.items()} for bucket in split)
    return fresh,holdout,stats
