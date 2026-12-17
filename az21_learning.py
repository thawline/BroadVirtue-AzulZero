"""Train-only heads for new-round supply and next player response."""
import torch
from torch import nn
from az_learning import Learner


class Learner21(Learner):
    def __init__(self):
        super().__init__()
        self.future=nn.Sequential(nn.Linear(self.value.in_features,64),nn.SiLU(),nn.Linear(64,10))

    def export(self):
        package=super().export()
        package["model"]={k:v for k,v in package["model"].items() if not k.startswith("future.")}
        return package

    def future_loss(self,h,b,policy):
        supply,reply=self.future(h).chunk(2,dim=1)
        # All-zero targets mark terminal, missing or pre-upgrade labels.
        next_round=-(b["supply"]*supply.log_softmax(-1)).sum(1)
        response=-(b["reply"]*reply.log_softmax(-1)).sum(1)
        return (.12*next_round+.08*response+.4*b["critical"].float()*policy).mean()


def upgrade(saved,model,opt,lr):
    """Migrate a trusted V2.0 checkpoint without dropping trained Adam moments."""
    missing,extra=model.load_state_dict(saved["student"],strict=False)
    expected=["future."+k for k in model.future.state_dict()]
    if extra or set(missing)!=set(expected):
        raise ValueError("unexpected V2.0 state")
    state=saved["optimizer"]
    group,=state["param_groups"]
    ids=opt.state_dict()["param_groups"][0]["params"]
    if group["params"]!=ids[:-len(expected)]:
        raise ValueError("incompatible optimizer parameter order")
    group.update(params=ids,lr=lr)
    opt.load_state_dict(state)
    for rows in saved["replay"].values():
        size=len(rows["x"])
        rows.update(supply=torch.zeros(size,5),reply=torch.zeros(size,5),
                    critical=torch.zeros(size,dtype=torch.bool))
