"""Fine-tune an export, upgrade the V2.0 training state or resume a V2.1 run."""
import argparse
from dataclasses import dataclass,asdict,replace
from datetime import datetime
import json
from pathlib import Path
import time

import torch
from agent import FORMAT
from records import ROOT,ID,put
from search import Engine
from az_selfplay import Replay
from az_learning import arena,optimize,validate
from az21_learning import Learner21,upgrade
from az21_selfplay import collect21
from train_v2 import Settings,load,save,VERSION as LEGACY
from search_match import DEFAULT

RUNS=ROOT/"az21_runs"
WEIGHTS=ROOT/DEFAULT
VERSION="az2.1-"+FORMAT
DEFAULT_ROUNDS=401


@dataclass(frozen=True)
class Recipe(Settings):
    seed:int=7216931
    games:int=37
    width:int=16
    block_sims:int=1024
    end_sims:int=2048
    block_cap:int=2
    end_cap:int=2
    old_sims:int=64
    updates:int=48
    lr:float=.000075
    capacity:int=24000
    eval_every:int=12
    groups:int=32
    eval_sims:int=64

    def __post_init__(self):
        super().__post_init__()
        if not self.sims<=self.heavy<=self.block_sims<=self.end_sims<=8192:
            raise ValueError("invalid tactical budgets")
        if any(k%self.sims for k in (self.heavy,self.block_sims,self.end_sims)):
            raise ValueError("all student budgets must be multiples of the base budget")
        if not 0<self.old_sims<=2048 or min(self.block_cap,self.end_cap)<0:
            raise ValueError("invalid historical budget or tactical caps")


class Deadline(Exception):
    pass


def stop_reason(folder,stop_at,now=None):
    if (folder/"pause.request").exists():
        return "manual"
    if stop_at and (time.time() if now is None else now)>=stop_at:
        return "timer"
    return None


def run(folder,iterations,device,resume=None,stop_at=None,cfg=None,initial=None,from_v2=None):
    torch.set_num_threads(2)
    if not 1<=iterations<=5000:
        raise ValueError("invalid iteration count")
    if sum(v is not None for v in (resume,initial,from_v2))>1:
        raise ValueError("Choose a single starting point")
    source=Path(resume or from_v2 or initial or WEIGHTS).resolve()
    saved=load(source)
    if (resume or from_v2) and saved.get("version")!=(VERSION if resume else LEGACY):
        raise ValueError("incompatible checkpoint")
    start=saved["iteration"] if resume or from_v2 else 0
    total=saved["total"] if resume or from_v2 else dict(
        games=0,positions=0,updates=0,validation_games=0,simulations=0,arena_games=0)
    cfg=Recipe(**saved["settings"]) if resume else (cfg or Recipe())
    torch.manual_seed(cfg.seed)
    model=Learner21().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.0001)
    if resume:
        model.load_state_dict(saved["student"])
        opt.load_state_dict(saved["optimizer"])
        pool=saved["pool"]
        best,best_at,origin=(saved[k] for k in ("champion","best_at","origin"))
    elif from_v2:
        if start!=106 or total["games"]!=5088:
            raise ValueError("expected the V2.0 round 106 checkpoint")
        upgrade(saved,model,opt,cfg.lr)
        origin=str(source.parent/"eval-000106.pt")
        best,best_at=model.export(),start
        torch.testing.assert_close(best["model"],load(origin)["model"],atol=0,rtol=0)
        pool={i:load(source.parent/f"eval-{i:06}.pt") for i in (86,106,70)}
    else:
        # An inference export contains no optimizer, history or replay data.
        if saved.get("format")!=FORMAT:
            raise ValueError("Expected an AzulZero inference export")
        missing,extra=model.load_state_dict(saved["model"],strict=False)
        if extra or any(not k.startswith(("future.","aux.")) for k in missing):
            raise ValueError("Incomplete inference model")
        best,best_at,origin=model.export(),0,str(source)
        pool={0:best}
    if not resume:
        for key in ("mixed","block","end","old_moves","refills","draws","chance","decided"):
            total[key]=0
    replay=Replay(cfg.capacity,saved["replay"] if resume or from_v2 else None)
    del saved
    folder.mkdir(parents=True,exist_ok=False)
    target=start+iterations
    print(folder,flush=True)

    def log(phase,**data):
        row=dict(time=time.time(),phase=phase,**data)
        line=json.dumps(row,ensure_ascii=False,allow_nan=False)
        with (folder/"log.jsonl").open("a",encoding="utf8") as f:
            f.write(line+"\n")
        if phase!="search":
            print(line,flush=True)

    def checkpoint(i):
        save(folder/"last.pt",dict(version=VERSION,iteration=i,settings=asdict(cfg),
             student=model.state_dict(),optimizer=opt.state_dict(),replay=replay.data,
             champion=best,best_at=best_at,pool=pool,origin=origin,total=total,target=target))

    save(folder/"weights.pt",model.export())
    save(folder/"champion.pt",best)
    checkpoint(start)
    log("start",version=VERSION,settings=asdict(cfg),device=device,origin=origin,
        resume=str(source) if resume else None,start=start,target=target,best_at=best_at,
        totals=total,stop_at=stop_at,per_iteration=cfg.games*len(cfg.players)+1,
        target_games=total["games"]+iterations*(cfg.games*len(cfg.players)+1))

    def safety():
        # If sleep or unusually slow work took us past the grace period, leave
        # the previously committed iteration intact. The unfinished one is retried.
        if stop_at and time.time()>=stop_at+80:
            raise Deadline

    for it in range(start+1,target+1):
        reason=stop_reason(folder,stop_at)
        if reason:
            log("paused",iteration=it-1,reason=reason,total=total)
            return
        begin=time.perf_counter()
        old=list(pool)[(it-(1 if 0 in pool else 107))%len(pool)]
        log("selfplay",iteration=it,opponent=old)
        save(folder/"history.pt",pool[old])
        teacher=Engine(folder/"weights.pt",device,cfg.width,cfg.cpuct)
        history=Engine(folder/"history.pt",device,8,cfg.cpuct)
        def progress(ply,finished,tables,stats):
            safety()
            log("search",iteration=it,ply=ply,finished=finished,tables=tables,stats=stats,opponent=old)
        try:
            fresh,valid,stats=collect21(teacher,history,cfg,it,progress)
        except Deadline:
            log("paused",iteration=it-1,reason="timer",total=total)
            return
        stats["opponent"]=old
        del teacher,history
        elapsed=time.perf_counter()-begin
        replay.append(fresh)
        log("learning",iteration=it,replay=replay.sizes())
        before=validate(model,valid,device)
        train=optimize(model,opt,replay,cfg,it,device)
        after=validate(model,valid,device)
        candidate=model.export()
        save(folder/"candidate.pt",candidate)
        test=None
        if it%cfg.eval_every==0 or it==target:
            def evaluating(n):
                safety()
                log("arena",iteration=it,players=n,against=best_at)
            try:
                result=arena(folder/"candidate.pt",folder/"champion.pt",
                             replace(cfg,width=min(8,cfg.width)),it,device,evaluating)
            except Deadline:
                log("paused",iteration=it-1,reason="timer",total=total)
                return
            result.update(iteration=it,against=best_at,settings=asdict(cfg),eval_width=min(8,cfg.width))
            put(folder/f"match-{it:06}.json",result)
            save(folder/f"eval-{it:06}.pt",candidate)
            test={k:v for k,v in result.items() if k not in ("settings","matches")}
            test["shares"]={str(r["n"]):r["share"] for r in result["matches"]}
            total["arena_games"]+=sum(m["games"] for m in result["matches"])
            if result["promoted"]:
                best,best_at=candidate,it
                pool[it]=best
                if len(pool)>6:
                    keep=(0,) if 0 in pool else (86,106)
                    del pool[next(k for k in pool if k not in keep)]
                save(folder/"champion.pt",best)
        total["games"]+=stats["train_games"]
        total["positions"]+=sum(len(rows["x"]) for rows in fresh.values())
        total["updates"]+=cfg.updates
        for key in ("validation_games","simulations","mixed","block","end","old_moves",
                    "refills","draws","chance","decided"):
            total[key]+=stats[key]
        checkpoint(it)
        (folder/"candidate.pt").replace(folder/"weights.pt")
        log("iteration",iteration=it,total=total,stats=stats,replay=replay.sizes(),best_at=best_at,
            selfplay_s=round(elapsed,3),elapsed=round(time.perf_counter()-begin,3),
            training=train,before=before,after=after,match=test,pool=list(pool))
    log("complete",iteration=target,best_at=best_at,total=total)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iterations",type=int)
    start=p.add_mutually_exclusive_group()
    start.add_argument("--resume",type=Path,help="Continue a local V2.1 last.pt")
    start.add_argument("--init",type=Path,help="Fine-tune weights with a fresh optimizer and replay")
    start.add_argument("--from-v2",type=Path,help="Upgrade a V2.0 round 106 last.pt")
    p.add_argument("--smoke",action="store_true",help="Small end-to-end test with reduced budgets")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--stop-at",type=datetime.fromisoformat,help="one-time local ISO timestamp")
    p.add_argument("--run-id")
    a=p.parse_args()
    if a.smoke and (a.from_v2 or a.resume):
        p.error("Use --smoke only when starting a fresh run from inference weights")
    name=a.run_id or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if not ID.fullmatch(name):
        p.error("invalid run ID")
    rounds=a.iterations
    if rounds is None:
        if a.resume:
            prior=load(a.resume)
            rounds=prior["target"]-prior["iteration"]
            del prior
        else:
            rounds=DEFAULT_ROUNDS if a.from_v2 else 1
    recipe=Recipe(games=4,holdout=1,width=2,sims=4,heavy=8,
                  block_sims=12,end_sims=16,old_sims=2,groups=1,
                  eval_sims=0,updates=1,per_mode=3,capacity=400) if a.smoke else None
    run(RUNS/name,rounds,a.device,a.resume,a.stop_at.timestamp() if a.stop_at else None,
        cfg=recipe,initial=a.init,from_v2=a.from_v2)


if __name__=="__main__":
    main()
