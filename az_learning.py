"""Search distillation, outcome training and equal-budget promotion matches."""
import math
import numpy as np
import torch
from torch import nn
from agent import Agent, FORMAT
from search import Engine
from search_match import compare


class Learner(Agent):
    def __init__(self):
        super().__init__()
        # These heads are training-only. Exports load directly in V1.5 Engine.
        self.aux = nn.Sequential(nn.Linear(self.value.in_features,64), nn.SiLU(), nn.Linear(64,5))

    def load_base(self, pack):
        if pack["format"] != FORMAT:
            raise ValueError("wrong engine/observation format")
        base=Agent()
        base.load_state_dict(pack["model"],strict=True)
        self.load_state_dict({**self.state_dict(),**base.state_dict()})

    def export(self):
        return dict(format=FORMAT, model={k:t.detach().cpu().clone() for k,t in
                    self.state_dict().items() if not k.startswith("aux.")})


def losses(model,batch,device):
    b={k:v.to(device) for k,v in batch.items()}
    x,counts=b["x"],b["visits"].float()
    pi=counts/counts.sum(1,keepdim=True)
    p,v,h=model.heads(x,b["legal"])
    logp=p.log_softmax(1)
    policy=-(pi*logp).sum(1)
    value=-(b["winner"]*v.log_softmax(1)).sum(1)
    extra=model.aux(h)
    valid=x[:,64:].reshape(-1,4,54)[:,:,53]
    margin=((extra[:,:4].tanh()-b["margin"]).square()*valid).sum(1)/valid.sum(1)
    left=(extra[:,4].sigmoid()-b["rounds"].float()).square()
    objective=(policy + value + .2*margin + .1*left).mean()
    if hasattr(model,"future_loss"):
        objective=objective+model.future_loss(h,b,policy)
    kl=policy+(pi*pi.clamp_min(1.e-10).log()).sum(1)
    # Includes ties for most visited action.
    agree=(counts.gather(1,p.argmax(1,keepdim=True))==counts.amax(1,keepdim=True)).float()
    stats=torch.stack((kl.mean(),value.mean(),margin.mean(),left.mean(),agree.mean())).detach()
    return objective,stats


def numbers(stats):
    if not torch.isfinite(stats).all():
        raise ValueError("non-finite diagnostics")
    return dict(zip(("policy_kl","value_ce","margin_mse","round_mse","agreement"),stats.tolist()))


@torch.inference_mode()
def validate(model,holdout,device):
    model.eval()
    modes={}
    for n,b in holdout.items():
        length=len(b["x"])
        metrics=[]
        for i in range(0,length,512):
            chunk={k:v[i:i+512] for k,v in b.items()}
            metrics.append(losses(model,chunk,device)[1]*len(chunk["x"]))
        modes[str(n)]=sum(metrics)/length
    return dict(overall=numbers(torch.stack(list(modes.values())).mean(0)),
                by_mode={n:numbers(v) for n,v in modes.items()})


def optimize(model,opt,replay,cfg,it,device):
    model.train()
    gen=torch.Generator().manual_seed(107*it+cfg.seed)
    metrics=[]
    for _ in range(cfg.updates):
        batch=replay.sample(cfg.per_mode,gen)
        opt.zero_grad(set_to_none=True)
        obj,stats=losses(model,batch,device)
        obj.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        metrics.append(stats)
    return numbers(torch.stack(metrics).mean(0))


def promotion(scores):
    # Rows are seed groups, each containing all rotations. Equal mode weights.
    # Map chance to zero and a sweep to one, so different table sizes compare.
    lift=np.stack([(np.asarray(row["per_seed"])-1/row["n"])/(1-1/row["n"])
                   for row in scores])
    samples=lift.mean(0)
    boot=np.random.default_rng(937).choice(samples,(4000,len(samples))).mean(1)
    lo,hi=map(float,np.quantile(boot,[.025,.975]))
    worst=float(lift.mean(1).min())
    if not math.isfinite(worst):
        raise ValueError("non-finite evaluation")
    return dict(gain=float(samples.mean()),interval=[lo,hi],worst=worst,
                promoted=bool(len(samples)>=16 and lo>1.e-6 and worst>=-.05))


def arena(candidate,incumbent,cfg,it,device,progress=None):
    a,b=[Engine(path,device,cfg.width,cfg.cpuct) for path in (candidate,incumbent)]
    matches=[]
    for n in cfg.players:
        if progress:
            progress(n)
        first=1_100_000_000+(cfg.seed+it*997)%400_000_000
        seeds=list(range(first,first+cfg.groups))
        matches.append(compare(a,n,seeds,cfg.eval_sims,cfg.eval_sims,
                               batch_groups=16,search_seed=44_031+it*113,opponent_engine=b))
    report=promotion(matches)
    report.update(matches=matches)
    return report
