"""Shared inference and action mapping for the two-player archive."""
import importlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
MAP=np.array([((a//30+1)%6)*30+(a//6%5)*6+(a%6+1)%6 for a in range(180)],np.int64)
def read(p):
    return json.loads(p.read_bytes())
def versions():
    return sorted(d.name for d in (BASE/'versions').iterdir() if (d/'model.json').exists())
def config(name):
    if name not in versions():raise ValueError('Available editions: '+', '.join(versions()))
    return read(BASE/'versions'/name/'model.json')
def description(action):
    source,t=divmod(int(action),30)
    color,row=divmod(t,6)
    return dict(action=int(action),source='center' if not source else 'factory '+str(source),
                color_index=color,destination='floor' if not row else 'line '+str(row))
class Leaf:
    def __init__(self,cfg):
        name='n'+str(cfg['net'])
        self.folder=BASE/'nets'/name
        self.state=SimpleNamespace(**torch.load(self.folder/'weights.pt',map_location='cpu',weights_only=True))
        self.forward=importlib.import_module('nets.'+name+'.network').forward
    def __call__(self,x):
        t=torch.as_tensor(x,dtype=torch.float32).contiguous()
        if t.shape!=(1,172) or not torch.isfinite(t).all():raise ValueError('Expected one finite observation')
        p,v=self.forward(self.state,t)
        return p,v
    def actor(self,x):
        p,v=self(x)
        w=v.softmax(1)
        return torch.cat([p,w[:,0:1]-w[:,2:3]],1).numpy()
    def check(self):
        examples=read(self.folder/'vectors.json')
        for row in examples:
            p,v=self([row['x']])
            for a,b in [(p,row['p']),(v,row['v'])]:
                torch.testing.assert_close(a[0],torch.tensor(b),atol=2e-5,rtol=2e-5)
        return examples
    def inspect(self,row):
        p,v=self([row['x']])
        legal=row['legal']
        if not legal or any(i<0 or i>=180 for i in legal):raise ValueError('Invalid action list')
        j=legal[int(p[0,legal].argmax())]
        return dict(prior=description(MAP[j]),wdl=v.softmax(1)[0].tolist())

