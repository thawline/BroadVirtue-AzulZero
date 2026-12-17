"""AzulZero V2: frozen-tree self-play -> replay -> student -> independent arena."""
import argparse
from dataclasses import dataclass, asdict
from datetime import datetime
import json
from pathlib import Path
import time
import torch
from agent import FORMAT, MODES
from az_selfplay import Replay, collect
from az_learning import Learner, optimize, validate, arena
from records import ROOT, ID, put
from search import Engine
from search_match import DEFAULT

RUNS=ROOT/"az_runs"
VERSION="az2.0-"+FORMAT


@dataclass(frozen=True)
class Settings:
    players: tuple = MODES
    seed: int = 26021
    games: int = 16
    holdout: int = 2
    sims: int = 128
    heavy: int = 512
    full_every: int = 8
    noise: float = .03
    width: int = 8
    cpuct: float = 1.35
    capacity: int = 12000
    per_mode: int = 64
    updates: int = 20
    lr: float = .00015
    eval_every: int = 5
    eval_sims: int = 32
    groups: int = 16

    def __post_init__(self):
        if (not self.players or len(set(self.players))!=len(self.players)
            or not set(self.players)<=set(MODES)):
            raise ValueError("choose distinct player counts in 2, 3, 4")
        limits=dict(seed=(0,400000000),games=(1,64),holdout=(1,8),sims=(1,2048),
                    heavy=(self.sims,4096),full_every=(1,10000),noise=(0,.5),width=(1,32),
                    cpuct=(.01,10),capacity=(1,200000),per_mode=(1,512),updates=(1,2000),
                    lr=(1.e-7,.01),eval_every=(1,10000),eval_sims=(0,2048),groups=(1,128))
        for key,(lo,hi) in limits.items():
            if not lo<=getattr(self,key)<=hi:
                raise ValueError(f"{key} must be in [{lo}, {hi}]")


def save(path,content):
    tmp=path.with_suffix(".tmp")
    torch.save(content,tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path,weights_only=True,map_location="cpu")


def run(folder, iterations, device, cfg=None, initial=None, resume=None):
    torch.set_num_threads(2)
    if not 1<=iterations<=10000:
        raise ValueError("iterations must be in [1,10000]")
    start=0
    if resume:
        saved=load(resume)
        if saved.get("version")!=VERSION:
            raise ValueError("resume requires a compatible V2 last.pt")
        cfg=Settings(**saved["settings"])
        start=saved["iteration"]
    else:
        cfg=cfg or Settings()
    torch.manual_seed(cfg.seed)
    model=Learner().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.0001)
    if resume:
        model.load_state_dict(saved["student"])
        opt.load_state_dict(saved["optimizer"])
        replay=Replay(cfg.capacity,saved["replay"])
        best, best_at, total, origin=(saved[k] for k in ("champion","best_at","total","origin"))
        del saved
    else:
        origin=str(initial or ROOT/DEFAULT)
        model.load_base(load(origin))
        replay=Replay(cfg.capacity)
        best=model.export()
        best_at=0
        total=dict(games=0,validation_games=0,positions=0,simulations=0,arena_games=0,updates=0)
    folder.mkdir(parents=True,exist_ok=False)
    print(folder,flush=True)
    target=start+iterations

    def log(phase,**info):
        row=dict(phase=phase,time=time.time(),**info)
        line=json.dumps(row,ensure_ascii=False,allow_nan=False)
        with (folder/"log.jsonl").open("a",encoding="utf8") as f:
            f.write(line+"\n")
        if phase!="search":
            print(line,flush=True)

    save(folder/"champion.pt",best)
    save(folder/"weights.pt",model.export())
    log("start",version=VERSION,settings=asdict(cfg),origin=origin,device=device,
        resume=str(resume) if resume else None,start=start,target=target,
        totals=total,best_at=best_at)
    for it in range(start+1,target+1):
        begin=time.perf_counter()
        log("selfplay",iteration=it)
        teacher=Engine(folder/"weights.pt",device,cfg.width,cfg.cpuct)
        def progress(ply,finished,tables,stats):
            log("search",iteration=it,ply=ply,finished=finished,tables=tables,stats=stats)
        fresh,holdout,stats=collect(teacher,cfg,it,progress)
        seconds=time.perf_counter()-begin
        del teacher
        replay.append(fresh)
        log("learning",iteration=it,replay=replay.sizes())
        before=validate(model,holdout,device)
        train=optimize(model,opt,replay,cfg,it,device)
        after=validate(model,holdout,device)
        candidate=model.export()
        save(folder/"candidate.pt",candidate)
        total["games"]+=stats["train_games"]
        total["validation_games"]+=stats["validation_games"]
        total["simulations"]+=stats["simulations"]
        total["positions"]+=sum(len(t["x"]) for t in fresh.values())
        total["updates"]+=cfg.updates
        test=None
        if it%cfg.eval_every==0 or it==target:
            def evaluating(n):
                log("arena",iteration=it,players=n,against=best_at)
            result=arena(folder/"candidate.pt",folder/"champion.pt",cfg,it,device,evaluating)
            result.update(iteration=it,against=best_at,settings=asdict(cfg))
            put(folder/f"match-{it:06}.json",result)
            test={k:v for k,v in result.items() if k not in ("settings","matches")}
            test["shares"]={str(r["n"]):r["share"] for r in result["matches"]}
            total["arena_games"]+=sum(r["games"] for r in result["matches"])
            save(folder/f"eval-{it:06}.pt",candidate)
            if result["promoted"]:
                best,best_at=candidate,it
                save(folder/"champion.pt",best)
        # Commit after all games, validation and any scheduled match finish.
        # Each next iteration uses new deterministic streams derived from its index.
        save(folder/"last.pt",dict(version=VERSION,settings=asdict(cfg),iteration=it,
             origin=origin,student=model.state_dict(),optimizer=opt.state_dict(),
             champion=best,best_at=best_at,total=total,replay=replay.data))
        (folder/"candidate.pt").replace(folder/"weights.pt")
        log("iteration",iteration=it,total=total,stats=stats,elapsed=round(time.perf_counter()-begin,3),
            selfplay_s=round(seconds,3),replay=replay.sizes(),best_at=best_at,training=train,
            before=before,after=after,match=test)
        if it<target and (folder/"pause.request").exists():
            log("paused",iteration=it)
            return
    log("complete",iteration=target,best_at=best_at,total=total)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iterations",type=int,default=3)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run-id",help=argparse.SUPPRESS)
    c=p.add_mutually_exclusive_group()
    c.add_argument("--resume",type=Path)
    c.add_argument("--init",type=Path)
    p.add_argument("--players",type=int,nargs="+",choices=MODES)
    for key,val in asdict(Settings()).items():
        if key!="players":
            p.add_argument("--"+key.replace("_","-"),type=type(val),help=f"default {val}")
    a=p.parse_args()
    kwargs={k:getattr(a,k) for k in asdict(Settings()) if getattr(a,k) is not None}
    if a.resume and kwargs:
        p.error("--resume preserves the entire recipe; use --init weights.pt for a new branch")
    name=a.run_id or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if not ID.fullmatch(name):
        p.error("invalid run ID")
    run(RUNS/name,a.iterations,a.device,Settings(**kwargs),a.init,a.resume)


if __name__=="__main__":
    main()
