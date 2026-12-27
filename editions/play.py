"""Offline example, real search on a seed and optional sequence of public moves."""
from editions_common import *
import argparse

class Search:
    def __init__(self,name):
        c=self.cfg=config(name)
        self.net=Leaf(c)
        self.agent=None
        if 'strength' in c:
            from extended.control import Agent
            self.agent=Agent(c)
            self.tb=self.agent.tb
        else:
            self.tb=importlib.import_module(c['engine']).Tables(1)
            if 'gain' in c:
                self.tb.configure(c['gain'])
                self.tb.enable_width(True)
    def observe(self,e):
        x,m=e.observation()
        self.tb.check(0,e.actor,e.round_number,x,m)
        return np.flatnonzero(m)
    def commit(self,a):
        return self.tb.step(0,int(a))
    @torch.inference_mode()
    def choose(self,e,legal,key):
        tb=self.tb
        buf=np.empty((1,172),dtype='f')
        if self.agent is None:
            import ceramic_endgame
            if len(legal)==1:return int(legal[0]),0
            solved=ceramic_endgame.solve(e,6,50000)
            if solved is not None:
                scores,_=solved
                return int((min if e.actor else max)(sorted(scores),key=lambda k:scores[k][0])),0
            budget=self.cfg['simulations']
            tb.start([0],[key],budget,0.,2)
            while (n:=tb.request(buf)):
                tb.submit(self.net.actor(buf[:n]))
            a=tb.finish()[0][0]
            return int(MAP[a]),budget
        x=np.empty_like(buf)
        tb.observe([0],x)
        gen=self.agent.stages([0],x,[int(e.actor)],[key],[legal])
        while True:
            ids,done=next(gen)
            if done:
                assert not ids and set(done)=={0}
                gen.close()
                return done[0]['a'],done[0]['sims']
            tb.focus(ids)
            while (n:=tb.request(buf)):
                tb.submit(self.net.actor(buf[:n]))
            assert tb.ready()==[0]
    def close(self):
        if self.agent:self.agent.close()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('edition',choices=versions())
    ap.add_argument('--search',action='store_true')
    ap.add_argument('--seed',type=int,default=230040)
    ap.add_argument('--moves',type=int,nargs='*',default=[])
    ap.add_argument('--input',type=Path)
    ap.add_argument('--key',type=int)
    a=ap.parse_args()
    torch.set_num_threads(1)
    if not a.search:
        if a.moves or a.key is not None:ap.error('Use --search for a move list or search key')
        net=Leaf(config(a.edition))
        rows=net.check()
        print('CPU reference checks passed:',len(rows))
        print(json.dumps(net.inspect(read(a.input) if a.input else rows[0]),indent=2))
        return
    if a.input:ap.error('Search uses --seed and --moves to rebuild the board')
    import ceramic_rl
    engine=Search(a.edition)
    try:
        e=ceramic_rl.Episode(2,a.seed)
        for action in a.moves:
            if action not in engine.observe(e):raise ValueError('Illegal move')
            ended=bool(e.step(action))
            assert ended==engine.commit(action)
            if ended:raise ValueError('Position already terminal')
        legal=engine.observe(e)
        key=a.key if a.key is not None else (88000000000000 if engine.agent else 40000000000)+a.seed*1024+2*len(a.moves)+int(e.actor)
        act,b=engine.choose(e,legal,key)
        assert act in legal
        print(json.dumps(dict(edition=a.edition,seat=e.actor,simulations=b,**description(act)),indent=2))
    finally:engine.close()
if __name__=='__main__':main()

