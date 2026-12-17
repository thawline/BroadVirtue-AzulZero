"""Offline multi-seat trainer. No network connections or platform accounts."""
import argparse
from datetime import datetime
import json
import math
import sys
import shutil
from pathlib import Path
import time
import torch

from agent import Agent, FORMAT, MODES
from rollout import collect
from arena import evaluate, RIVALS, SUITE, SEED
from records import RUNS, ROOT, ID, VERSION, put, history, best


def benchmark(model, modes, seeds, device, folder, iteration, total, log):
    assert SUITE == VERSION
    results = {}
    model.eval()
    for n in modes:
        stats = {}
        for rival in RIVALS:
            log(phase="evaluating", players=n, opponent=rival, at=iteration)
            stats[rival] = evaluate(model,n,range(SEED, SEED+seeds),rival,device)
            log(at=iteration, **stats[rival])
        results[str(n)] = stats
    # One immutable version per complete benchmark. Do not rank partial suites.
    path = folder / f"arena-{iteration:08d}.pt"
    torch.save(dict(format=FORMAT,model=model.state_dict()),path)
    put(path.with_suffix(".json"),dict(suite=SUITE,iteration=iteration,
                                       total=total,seeds=seeds,results=results))
    rows = history(seeds)
    leaders = ROOT/"champions"/str(seeds)
    leaders.mkdir(parents=True,exist_ok=True)
    for n in modes:
        top = best(rows,n)
        if ROOT/top["file"] == path or not (leaders/f"{n}p.pt").exists():
            tmp = leaders/f"{n}p-{folder.name}.tmp"
            shutil.copyfile(ROOT/top["file"],tmp)
            tmp.replace(leaders/f"{n}p.pt")
            put(leaders/f"{n}p.json",top)
    log(phase="rated", at=iteration, ratings={n:r["greedy"]["elo"] for n,r in results.items()})


def update(model, opt, data, modes, epochs=2):
    x, legal, action, old_logp, old_v, target = data
    n = x[:, 61:64].argmax(1)+2
    weights = torch.zeros_like(old_v)
    count = {}
    for mode in modes:
        mask = n == mode
        count[str(mode)] = int(mask.sum())
        weights[mask] = len(x) / (len(modes)*count[str(mode)])
    advantage = target[:, 0] - old_v
    results = []
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=x.device).split(512):
            logits, values = model(x[idx], legal[idx])
            logp = logits.log_softmax(-1)
            lp = logp.gather(1, action[idx, None])[:, 0]
            ratio = (lp-old_logp[idx]).exp()
            a = advantage[idx]
            policy = -torch.minimum(ratio*a, ratio.clamp(0.8,1.2)*a)
            value = -(target[idx] * values.log_softmax(-1)).sum(-1)
            entropy = -(logp.exp()*logp).sum(-1)
            loss = ((policy+0.5*value-0.01*entropy) * weights[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            results.append(torch.stack([policy.mean(),value.mean(),entropy.mean()]).detach())
    metrics = torch.stack(results).mean(0).tolist()
    if not all(map(math.isfinite, metrics)):
        raise ValueError("training diverged")
    return dict(steps=count, policy=metrics[0], value_ce=metrics[1], entropy=metrics[2])


def run(args):
    torch.set_num_threads(2)
    device = args.device
    model = Agent().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00025)
    start, total = 0, {str(n):0 for n in MODES}
    modes = args.players
    if args.resume or args.init:
        ckpt = torch.load(args.resume or args.init, map_location="cpu", weights_only=True)
        if ckpt["format"] != FORMAT:
            raise ValueError(f"Training rules or model mismatch: expected {FORMAT}, got {ckpt.get('format')}")
        model.load_state_dict(ckpt["model"])
        if args.resume:
            opt.load_state_dict(ckpt["optimizer"])
            start, total, modes, args.seed, args.games = (
                ckpt[k] for k in ("iteration", "total", "modes", "seed", "games"))
    run_dir = RUNS / (args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run_dir.mkdir(parents=True)
    def log(**event):
        line = json.dumps(dict(event, time=time.time()), ensure_ascii=False)
        print(line, flush=True)
        with (run_dir/"log.jsonl").open("a", encoding="utf-8") as f:
            f.write(line+"\n")
    log(folder=str(run_dir), format=FORMAT, device=device, modes=modes,
        params=sum(p.numel() for p in model.parameters()),
        seed=args.seed, games_per_mode=args.games, eval_seeds=args.eval_seeds,
        resume=args.resume, init=args.init, start=start, target=start+args.iterations,
        eval_every=args.eval_every, suite=SUITE)
    def paused(at):
        if (run_dir/"pause.request").exists() and at < start+args.iterations:
            log(phase="paused",at=at)
            return True
        return False
    for it in range(start+1, start+args.iterations+1):
        then = time.monotonic()
        torch.manual_seed(args.seed+it)
        env_seed = (args.seed+it*10007) % 1_000_000_000
        model.eval()
        data, supply = collect(model, modes, args.games, env_seed, device)
        model.train()
        stats = update(model, opt, data, modes)
        for n in modes:
            total[str(n)] += args.games
        tmp = run_dir/"pending.pt"
        torch.save(dict(format=FORMAT, model=model.state_dict(), optimizer=opt.state_dict(),
                        iteration=it, total=total, modes=modes, seed=args.seed, games=args.games), tmp)
        tmp.replace(run_dir/"last.pt")
        log(phase="training",iteration=it, total=total, supply=supply,
            seconds=round(time.monotonic()-then,3), **stats)
        if paused(it):
            return
        if args.eval_every and it % args.eval_every == 0 and it < start+args.iterations:
            benchmark(model,modes,args.eval_seeds,device,run_dir,it,total,log)
            if paused(it):
                return
    benchmark(model,modes,args.eval_seeds,device,run_dir,start+args.iterations,total,log)
    torch.save(dict(format=FORMAT, model=model.state_dict()), run_dir/"weights.pt")
    log(phase="complete",complete=True, weights_bytes=(run_dir/"weights.pt").stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--players", nargs="+", type=int, choices=MODES, default=list(MODES))
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--games", type=int, default=16, help="episodes per mode per iteration")
    parser.add_argument("--eval-seeds", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=25, help="0 = final only")
    parser.add_argument("--run-id", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", help="last.pt, continue with original modes and optimizer")
    start.add_argument("--init", help="weights.pt, start a new experiment")
    args = parser.parse_args()
    if args.eval_every < 0 or (args.run_id and not ID.fullmatch(args.run_id)):
        parser.error("invalid interval or run ID")
    if len(set(args.players)) != len(args.players) or not 1 <= args.games <= 512:
        parser.error("use distinct player counts and 1..512 games per mode")
    if args.iterations < 0 or not 1 <= args.eval_seeds <= 128 or not 0 <= args.seed <= 999999999:
        parser.error("invalid iteration count, eval seeds or seed")
    if args.resume and any(a.split("=")[0] in {"--players", "--games", "--seed"} for a in sys.argv):
        parser.error("--resume keeps player counts, games and seed. Use --init to change them.")
    torch.manual_seed(args.seed)
    run(args)
