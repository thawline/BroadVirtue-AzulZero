"""Colour odds without replacement. The recycle bin must be the one at scoring."""
from math import comb
import numpy as np


def counts(x):
    return np.rint(x[50:60].reshape(2,5)*20).astype(np.int64)


def quantities(x):
    return np.rint(x[:50].reshape(10,5)*4).astype(np.int64).sum(0)


def draw_plan(bag,bin_at_deal,take):
    """Exact next-draw probabilities, expected quantities and P(at least one).
    If a round is in progress, the eventual bin is contingent on future plays.
    """
    piles=np.asarray([bag,bin_at_deal])
    if piles.shape!=(2,5) or (piles<0).any() or not np.issubdtype(piles.dtype,np.integer):
        raise ValueError("expected two nonnegative integer count vectors")
    if not isinstance(take,(int,np.integer)) or take<1:
        raise ValueError("invalid draw count")
    left=int(take)
    first=np.zeros(5)
    expected=np.zeros(5)
    missed=np.ones(5)
    for p in piles:
        size=int(p.sum())
        k=min(left,size)
        if k:
            if left==take:
                first=p/size
            expected+=p*(k/size)
            missed*=np.array([comb(size-int(c),k)/comb(size,k) for c in p])
            left-=k
    return dict(next_tile=first,expected=expected,at_least_one=1.-missed,drawn=int(take)-left)


def target_after_deal(old_x,new_x):
    """Training label only. Undo the random draw by counting all supplied tiles.
    This uses no episode RNG. The bin at scoring already includes newly discarded tiles.
    """
    bag,_=counts(old_x)
    after=counts(new_x).sum(0)
    dealt=quantities(new_x)
    bin_at_deal=after+dealt-bag
    if (bin_at_deal<0).any() or np.any((bag+bin_at_deal)>20):
        raise ValueError("incorrect supply across deal")
    demand=int(20+8*np.argmax(old_x[61:64]))
    odds=draw_plan(bag,bin_at_deal,demand)
    if dealt.sum()!=odds["drawn"] or not odds["drawn"]:
        raise ValueError("inconsistent draw size")
    return (odds["expected"]/odds["drawn"]).astype(np.float32),int(bag.sum())<demand


def demo():
    """Reproduce a late round from one offline, seeded three-seat run."""
    import torch
    from search import native, Engine
    from train_v21 import WEIGHTS
    torch.set_num_threads(2)
    engine=Engine(WEIGHTS)
    env=native.Episode(3,67121)
    while True:
        x,mask=env.observation()
        if env.round_number==2 and quantities(x).sum()<=4:
            bag,bin_now=counts(x)
            if bag.sum()<28:
                raise RuntimeError("this example requires a full draw without recycling")
            p=draw_plan(bag,bin_now,28)
            r=engine.analyze([native.SearchTree(env,3414)],1024)[0]
            return dict(bag=bag.tolist(),next_tile=p["next_tile"].tolist(),
                        expected_28=p["expected"].tolist(),visits=sum(r["visits"]),
                        simulated_deals=r["draws"],max_depth=r["max_depth"])
        if env.step(int(engine.infer(x[None],mask[None])[0,:300].argmax())):
            raise RuntimeError("example not reached")


if __name__=="__main__":
    import json
    print(json.dumps(demo(),indent=2))
