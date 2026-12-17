"""Seat-balanced offline A/B with frozen weights and independent search RNGs."""
import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import time
import numpy as np
import torch
from records import ROOT, put
from search import Engine, Metrics, native
from rollout import shares

DEFAULT = "weights/azulzero-v2.1-50k.pt"


def group(engine, n, seeds, budget, rival, search_seed, metrics, opponent_engine=None):
    # Do not derive a rollout's RNG from its real deal seed.
    envs = [native.Episode(n,seed) for seed in seeds for _ in range(n)]
    # Each algorithm owns its cache. A low-budget opponent cannot borrow the
    # high-budget player's visits, even though the network weights are shared.
    def tree_seed(i,seat):
        if opponent_engine is not None:
            # Same per-seat streams across rotations, including the identity control.
            return search_seed+i//n+seat*100000000
        return search_seed+i+((seat-i%n)%n)*100000000
    trees = [{seat:native.SearchTree(e, tree_seed(i,seat))
              for seat in range(n) if (budget if seat==i%n else rival)}
             for i,e in enumerate(envs)]
    active = list(range(len(envs)))
    while active:
        # Align the thinking seat across many tables. Other seats play to the
        # next candidate turn, including any consecutive turns across rounds.
        for side,sims in enumerate((rival,budget)):
            while True:
                ids = [i for i in active if int(envs[i].actor==i%n)==side]
                if not ids:
                    break
                net = opponent_engine if side == 0 and opponent_engine is not None else engine
                moves = metrics[side].batch(net,[envs[i] for i in ids],
                                            [trees[i][envs[i].actor] for i in ids] if sims else [],sims)
                for i,move in zip(ids,moves):
                    if envs[i].step(move):
                        active.remove(i)
                    else:
                        for tree in trees[i].values():
                            tree.advance(move,envs[i])
                if side == 1:
                    break
    records=[]
    for i,env in enumerate(envs):
        r=env.result()
        if not any(lines for _,lines in r):
            raise RuntimeError("non-terminal score")
        records.append(dict(seed=seeds[i//n],seat=i%n,share=float(shares(r)[i%n]),
                            result=r,rounds=env.round_number))
    return records


def compare(engine,n,seeds,budget,rival=0,batch_groups=8,search_seed=3000021,opponent_engine=None):
    if n not in (2,3,4) or not seeds or batch_groups < 1:
        raise ValueError("empty comparison")
    start=time.perf_counter()
    metrics=Metrics(),Metrics()
    records=[]
    for j in range(0,len(seeds),batch_groups):
        records.extend(group(engine,n,seeds[j:j+batch_groups],budget,rival,search_seed+j*n,
                             metrics,opponent_engine))
    matrix=np.array([r["share"] for r in records]).reshape(-1,n)
    means=matrix.mean(1)
    samples=np.random.default_rng(73).choice(means,(4000,len(means))).mean(1)
    interval=np.quantile(samples,[.025,.975]).tolist() if len(seeds)>=8 else None
    desc = metrics[1].summary()
    if desc["simulations"] != budget*desc["moves"]:
        raise RuntimeError("budget mismatch")
    return dict(n=n,budget=budget,rival=rival,games=len(records),share=float(matrix.mean()),
                by_seat=matrix.mean(0).tolist(),interval=interval,per_seed=means.tolist(),
                candidate=desc,opponents=metrics[0].summary(),
                wall_s=round(time.perf_counter()-start,3),records=records)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--weights",default=DEFAULT)
    p.add_argument("--players",nargs="+",type=int,choices=(2,3,4),default=[2,3,4])
    p.add_argument("--budgets",nargs="+",type=int,default=[0,32,128,512,2048])
    p.add_argument("--rival",type=int,default=0,help="per-move budget of the other seats")
    p.add_argument("--groups",type=int,default=8)
    p.add_argument("--batch-groups",type=int,default=8)
    p.add_argument("--width",type=int,default=8)
    p.add_argument("--cpuct",type=float,default=1.35)
    p.add_argument("--seed",type=int,default=1900000000)
    p.add_argument("--search-seed",type=int,default=3000021)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    if (min(args.budgets)<0 or max(args.budgets)>8192 or not 0<=args.rival<=8192 or not 1<=args.groups<=1024
        or not 1<=args.batch_groups<=32 or not 0<=args.seed<2_100_000_000
        or not 0<=args.search_seed<1_000_000_000):
        p.error("invalid budget, group count or seed")
    torch.set_num_threads(2)
    engine=Engine(args.weights,args.device,args.width,args.cpuct)
    # Warm up neural inference, excluding CUDA context creation from comparisons.
    x,m=native.Episode(2,1).observation()
    engine.infer(x[None],m[None])
    out=ROOT/"search_runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    config=dict(vars(args),sha256=hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
                hardware=torch.cuda.get_device_name(0) if args.device=="cuda" else "CPU")
    print(out,flush=True)
    put(out/"config.json",config)
    seeds=list(range(args.seed,args.seed+args.groups))
    for sims in args.budgets:
        for n in args.players:
            result=compare(engine,n,seeds,sims,rival=args.rival,batch_groups=args.batch_groups,
                           search_seed=args.search_seed)
            put(out/f"{n}p-S{sims}.json",result)
            print(n,sims,round(result["share"],4),result["candidate"]["simulations_s"],
                  result["wall_s"],flush=True)
    put(out/"complete.json",{"ok":True})
    from search_report import render
    render([out],out/"report.html")


if __name__=="__main__":
    main()
