"""Single-position CPU port of the archived search controllers."""
import copy, json, time, importlib, sys
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
import short443, free45, settlement51
from editions_common import MAP
inv=np.argsort(MAP)
HERE=Path(__file__).resolve().parent
now=time.perf_counter_ns
N=6
K=24
GEO=24
tensor=torch.as_tensor
def representatives(x):
    n=len(x)
    f=x[:,:25].reshape(n,5,5)
    rep=np.tile(np.arange(6),(n,1))
    for j in range(1,5):
        rep[:,j]=(f[:,:j+1]==f[:,j:j+1]).all(2).argmax(1)
    return rep.repeat(30,axis=1)*30+np.arange(180)%30

def counts(x):
    pools=np.rint(x[:,154:164]*20).astype('i4').reshape(-1,2,5)
    return np.where(pools[:,0].sum(1,keepdims=True)>0,pools[:,0],pools[:,1])

def eligible(x):
    # Native observations in canonical game layout. All available drafts must lead to compatible refills.
    if (x[:30]>0).sum()!=1:return 0
    _,a,z,sgn,_=settlement51.expand(x.reshape(1,-1))
    if len(a)<2 or sgn[0]==0 or not np.all(sgn==sgn[0]) or not (z[:,168]==1).all():return 0
    bags=counts(z)
    if not (bags==bags[0]).all() or bags[0].sum()<20:return 0
    return len(a)

def flags(x):
    return [int(eligible(row)) if np.count_nonzero(row[:30])==1 else 0 for row in x]

@torch.inference_mode()
def response(net,x,actions):
    # Candidate actions are in the referee's order. No history of subsequent moves is read.
    owner,acts,child,side,_=settlement51.expand(x)
    pick=MAP[acts]==actions[owner]
    np.testing.assert_array_equal(owner[pick],np.arange(len(x)))
    z=child[pick]
    assert (side[pick]==-1).all() and (z[:,167]==1).all() and (z[:,164]==1).all()
    packed=net(z)
    ps=[packed[:,180:]]
    center=z[:,25:30]*20
    rest=z[:,:25].reshape(-1,5,5)
    ctx=np.column_stack([center.max(1)/5.,center.sum(1)/10.,(center>0).sum(1)/5.,
        (rest.sum(2)>0).sum(1)/5.,z[:,170],z[:,90],z[:,152],(z[:,91]-z[:,153])*10])
    # Estimate how likely we are to secure the starter immediately after
    # each of the opponent's three most likely factory responses.
    pr=packed[:,:180]
    top=np.argsort(-pr[:,:150],axis=1)[:,:3]
    owner,acts,grand,side,_=settlement51.expand(z)
    keep=(top[owner]==acts[:,None]).any(1)&(pr[owner,acts]>.00001)&(side==-1)&(grand[:,167]==1)
    parent=owner[keep];w=pr[parent,acts[keep]]
    mass=np.bincount(parent,weights=w,minlength=len(x))
    ctrl=np.zeros(len(x));fav=np.zeros(len(x))
    if len(parent):
        prob=net(grand[keep])[:,:180]
        ctrl=np.bincount(parent,weights=w*prob[:,150:].sum(1),minlength=len(x))
        fav=np.bincount(parent,weights=w*(prob.argmax(1)>=150),minlength=len(x))
    return np.column_stack([*ps,ctx,mass,ctrl,fav]).astype('f')

def predict(model,net,x,actions):
    h=response(net,x,actions)
    return torch.sigmoid(((torch.from_numpy(h)-model['mean'])/model['std'])@model['weights']+model['bias']).numpy()

def group_prob(p,rep):
    return torch.zeros_like(p).scatter_add_(1,rep,p)

def at(x,k):
    return x.gather(1,k)

def gap(x):
    v=x.topk(2,1).values
    return v[:,0]-v[:,1]

def entropy(x):
    return -(x*x.clamp_min(1.e-20).log()).sum(1)/4.

def each(d,i):
    return {k:v[i] for k,v in d.items()}

def checkpoint44(pub,act,pi,u):
    return dict(a=at(pub['rep'],tensor(act).long().reshape(-1,1)).flatten(),p=group_prob(tensor(pi),pub['rep']),v=tensor(u))

@torch.no_grad()
def encode_base(pub,current,early,stage):
    # early is the last completed checkpoint, never a later result.
    prior,child,valid=pub['prior'],pub['child'],pub['unique']
    p,q=current['p'],early['p']
    a,b=current['a'],early['a']
    v,w=current['v'],early['v']
    novelty=(p-q).abs().sum(1)*.5
    cols=[v,v.abs(),v-w,novelty,gap(p),entropy(p),gap(q),entropy(q),(a!=b).float(),
          (a!=prior.argmax(1)).float(),(a!=p.argmax(1)).float(),(a!=child.argmax(1)).float(),
          (p-prior).abs().sum(1)*.5,at(p,a[:,None]).flatten(),at(prior,a[:,None]).flatten(),
          torch.full_like(v,(0.,.5,.75,1.)[stage])]
    context=torch.cat([pub['context'],torch.stack(cols,1)],1)
    # Always retain both search winners and the strongest candidates from each signal.
    pool=p+q+prior+child
    pool.scatter_add_(1,torch.stack([a,b],1),torch.full((len(a),2),5.,device=p.device))
    idx=pool.masked_fill(~valid,-1.).topk(K,1).indices
    legal=at(valid,idx)
    feats=[]
    for prob in (p,q,prior,child):
        y=at(prob,idx)
        feats.extend([y,y.clamp_min(1e-8).log().clamp_min(-12.)/6,
            (idx==prob.argmax(1,keepdim=True)).float()])
    feats.extend([(idx==a[:,None]).float(),(idx==b[:,None]).float(),(idx//30==5).float()])
    op=pub['op'].gather(1,(idx//6).unsqueeze(-1).expand(-1,-1,47))
    x=torch.cat([torch.stack(feats,2),F.one_hot(idx%6,6).float(),op],2)
    row=idx%6
    reply=pub['reply'].gather(1,(idx//6).unsqueeze(-1).expand(-1,-1,9))
    count=(10*reply[:,:,7]).round()
    missing=((1-at(pub['pattern'],row.clamp_max(4)))*(row+1)).round()*(row<5)
    extra=torch.stack([((count-missing).clamp_min(0.)/7.),((count==missing)&(row<5)).float(),
             pub['floor'].expand_as(count)],2)
    x=torch.cat([x,reply,extra],2)
    base=at(.48*p+.19*q+.18*child+.15*prior,idx).clamp_min(1.e-7).log()
    return dict(x=x,c=context,base=base,idx=idx,legal=legal,raw=a)

@torch.no_grad()
def encode44(pub,current,early,stage):
    z=encode_base(pub,current,early,stage)
    z['geo']=pub['geo'].gather(1,z['idx'][:,:,None].expand(-1,-1,GEO))
    return z

def stopping(total,priority,cutoff,lead,changed,disagree,drift,swing,close,strength):
    if strength<=0:
        raise ValueError('This archive uses positive effort factors.')
    if total<2048:
        need=priority-cutoff+.095*strength+.047*disagree+.046*changed+.036*close+.035*(lead<.15)
        confident=not changed and not disagree and lead>.72 and swing<.045 and drift<.12
        if confident and (priority<cutoff or lead>.94):
            return False,'consensus',float(need)
        more=need>=0 or changed or lead<.27 or (total==128 and lead<.57)
        return bool(more),'extend' if more else 'stable',float(need)
    # Higher strength discounts the cost of a second opinion on unsettled moves.
    signal=.110*changed+.23*drift+.32*swing+.075*(lead<.13)+.042*disagree+.030*close+.032*(lead<.35)
    gain=signal*(2048./total)**.55-.158/strength
    return bool(gain>0),'unsettled' if gain>0 else 'diminishing',float(gain)


class Extras:
    def __init__(self):
        meta=json.loads((HERE/'metadata.json').read_bytes())
        tensors=torch.load(HERE/'components.pt',map_location='cpu',weights_only=True)
        self.features=meta['features']
        self.rank_inputs=meta['rank_inputs']
        self.levels=np.asarray(meta['levels'])
        self.probe={k:tensors['probe_'+k] for k in ['mean','std','weights','bias']}
        self.graphs={}
        for name,keys in meta['graphs'].items():
            module=importlib.import_module('extended.'+name)
            self.graphs[name]=(module.forward,SimpleNamespace(**{k:tensors[v] for k,v in keys.items()}))

    def run(self,key,*args):
        fn,state=self.graphs[key]
        return fn(state,*[torch.as_tensor(a) for a in args])

    def public(self,x,seats):
        return dict(zip(self.features,self.run('public',x,seats,representatives(x)),strict=True))

    def policy(self,x):
        return np.vstack([self.run('policy',row[None],representatives(row[None])).numpy() for row in x])

    def begin(self,x,seats,mcts=None):
        assert len(x)==1
        if mcts is None:
            pi=np.zeros((1,180),'f');a=np.zeros(1,'i8');v=np.zeros(1,'f')
        else:a,pi,v=mcts
        return self.run('candidates',x,np.asarray(seats,'i8'),representatives(x),pi,np.asarray(a,'i8'),
                        np.asarray(v,'f'),np.full(1,mcts is not None,bool)).numpy()

    def rank(self,data):
        return self.run('rank',*[data[k] for k in self.rank_inputs])
    @torch.inference_mode()
    def finish(self,x,pack,compare=False):
        idx=pack[:,:,0].astype('i8')
        act=MAP[idx]
        valid=pack[:,:,1]>0
        i,j=np.nonzero((x[:,164:165]>.5)&(act>=30)&valid)
        p=np.where(x[:,164:165]>.5,1.,x[:,165:166]).astype('f').repeat(N,axis=1)
        if len(i):p[i,j]=predict(self.probe,self.policy,x[i],act[i,j])
        geo=pack[:,:,83:107]
        y=pack[:,:,-7:-1]
        extra=np.stack([p,p-y[:,:,3],p*geo[:,:,5],p*geo[:,:,16],p*geo[:,:,15],p*geo[:,:,8]],2)
        f=dict(x=torch.from_numpy(np.concatenate([pack[:,:,3:],extra],2)),
            valid=torch.from_numpy(valid),base=torch.from_numpy(pack[:,:,2]))
        score=self.run('judge',f['x'],f['valid'],f['base'])
        decision=score.numpy().argmax(1)
        top=idx[np.arange(len(x)),decision]
        return top,score.numpy(),idx,p,None

class Agent:
    def __init__(self,conf):
        module=conf['engine']
        with np.load(HERE/'weights45.npz') as params:self.nnue=free45.Net(dict(params))
        with np.load(HERE/'short443.npz') as quick:self.quick=dict(quick)
        self.g=Extras()
        self.levels=self.g.levels
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.strength=conf['strength']
        self.bias=conf['bias']
        self.probe=conf['probe']
        self.tb=importlib.import_module(module).Tables(1)
        self.tb.configure(.875)
        self.version=4600000
        self.stages=self.epochs
        if module!='fast443':
            self.tb.puct47(conf['variant'],conf['cpuct'],conf['fpu'])
            self.version=4700000
        if module=='reuse47':
            self.version=4770000
            self.tb.retain47(conf['retain'])
            self.stages=self.continuous
    def close(self):
        self.pool.shutdown(wait=True)
    def quickprior(self,x,moves):
        feat=short443.features(x,moves)
        for i in [0,2]:feat=np.maximum(feat@self.quick[f'w{i}']+self.quick[f'b{i}'],0.)
        logits=(feat@self.quick['w4']).flatten()
        ans=np.full(180,-30,'f')
        ans[moves]=logits-logits.max()
        return ans

    @torch.inference_mode()
    def epochs(self,ids,x,seats,keys,legal):
        n=len(ids)
        assert n==len(set(ids))==len(x)==len(seats)==len(keys)==len(legal)>0
        seats=np.asarray(seats,dtype='i8')
        start=now() # telemetry only
        out=[dict(kind='forced',a=int(m[0]),reason='forced',sims=0,proof=0,nodes=0,nn_nodes=0,trace=[],ns=0) for m in legal]
        adjust=np.zeros((n,180),'f')
        def scout(i):
            m=inv[legal[i]]
            prior=self.quickprior(x[i],m)
            a=int(prior.argmax())
            risk=float(np.clip(1.+np.partition(prior[m],-2)[-2]/4.,0.,1.))
            z=out[i]
            if x[i,170]>=.49:
                move,nodes,lo,hi,status=free45.prove(x[i],a,int(self.probe*(.25+.75*risk)))
                z['nodes']=int(nodes)
                if status:
                    z.update(a=int(MAP[move]),kind='proof',proof=int(status),prior=int(MAP[a]),lo=int(lo),hi=int(hi),
                             reason='proof',ns=now()-start)
                    return
            b,d,count,work,leaves,hits,complete,value=self.nnue.scout(x[i],prior,risk,.10,True)
            assert d and np.isfinite(value[m]).all()
            v=value[m]
            adjust[i,m]=np.clip((v-v.max())*(2.15 if complete else 1.35),-1.55,0.)
            z.update(depth=d,nn_nodes=count,nn_work=work,settled=bool(complete),quick=int(MAP[a]),scout=int(MAP[b]))
        active=[i for i,m in enumerate(legal) if len(m)>1]
        list(self.pool.map(scout,active))
        live=np.array([i for i in active if not out[i]['proof']],dtype='i8')
        finished={ids[i]:out[i] for i in range(n) if out[i]['proof'] or len(legal[i])==1}
        if not len(live):
            yield [],finished
            return
        for j in range(0,len(live),32):
            part=live[j:j+32]
            pack=self.g.begin(x[part],seats[part])
            selected,score,idx,_,_=self.g.finish(x[part],pack)
            for k,i in enumerate(part):
                valid=pack[k,:,1]>.5
                v=score[k,valid]-pack[k,valid,2]
                adjust[i,idx[k,valid]]+=np.clip(.8*(v-v.mean()),-1.5,1.5)
                out[i]['reply']=int(MAP[selected[k]])
        tb=self.tb
        pub=self.g.public(x[live],seats[live])
        buf=np.empty((len(live),172),'f')
        prev=None
        epoch=0
        goal=128
        while len(live):
            if prev is None or target==10000:
                self.version+=1
                tb.activate([2 if f else 1 for f in flags(x[live])])
                tb.start([ids[i] for i in live],[keys[i]+epoch*100000000019 for i in live],goal,0.,self.version)
                tb.inject(adjust[live]*self.bias)
            else:
                tb.advance43([ids[i] for i in live],goal-target)
            target=goal
            current_ids=[ids[i] for i in live]
            yield current_ids,finished
            finished={}
            tb.focus(current_ids)
            moves,pi,u,num,_=tb.snapshot43()
            moves=np.asarray(moves,dtype='i8')
            assert np.all(np.asarray(num)==target) and np.all(moves>=0)
            total=epoch*10000+target
            if epoch:
                # Beyond one native tree, merge equally sized independent estimates.
                pi=(pi+epoch*old_pi)/(epoch+1)
                u=(u+epoch*old_u)/(epoch+1)
                moves=pi.argmax(1)
            cur=checkpoint44(pub,moves,pi,u)
            p=cur['p'].cpu().numpy()
            a=cur['a'].cpu().numpy()
            if total<2048:
                level=(128,512,1024).index(total)
                feat=encode44(pub,cur,cur if prev is None else prev,level)
                best,priorities=self.g.rank(feat)
                pr=priorities.cpu().numpy()
                rank=best.cpu().numpy()
                assert np.isfinite(pr).all()
            else:
                rank=pub['child'].argmax(1).cpu().numpy()
            chosen=moves.copy()
            if total==128:
                for j in range(0,len(live),32):
                    s=slice(j,j+32);part=live[s]
                    pack=self.g.begin(x[part],seats[part],(moves[s],pi[s],u[s]))
                    chosen[s]=self.g.finish(x[part],pack)[0]
            assert np.isfinite(p).all() and np.isfinite(u).all()
            lead=np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2]
            drift=np.abs(p-prev['p'].cpu().numpy()).sum(1)*.5 if prev is not None else np.zeros(len(live))
            keep=[]
            for k,i in enumerate(live):
                z=out[i]
                old=z['trace'][-1] if z['trace'] else None
                canonical=int(MAP[a[k]])
                changed=old is not None and old['top']!=canonical
                swing=abs(float(u[k])-old['v']) if old is not None else 0.
                disagree=bool(a[k]!=rank[k] or (total==128 and a[k]!=chosen[k]))
                close=bool(x[i,170]>=.39 and abs(x[i,91]-x[i,153])<.0125)
                priority=float(pr[k]) if total<2048 else None
                cutoff=float(self.levels[seats[i],level]) if total<2048 else None
                extend,reason,net=stopping(total,priority,cutoff,float(lead[k]),changed,disagree,float(drift[k]),swing,close,self.strength)
                z['trace'].append(dict(n=total,top=canonical,action=int(MAP[chosen[k]]),v=float(u[k]),lead=float(lead[k]),
                    drift=float(drift[k]),priority=priority,cutoff=cutoff,changed=changed,disagree=disagree,close=close,
                    net=net,decision=reason))
                if extend:keep.append(k)
                else:
                    z.update(kind='search_response' if total==128 else 'search',sims=total,
                        a=int(MAP[chosen[k]]),reason=reason,ns=now()-start)
                    assert z['a'] in legal[i]
                    finished[ids[i]]=z
            if not keep:break
            ix=tensor(np.asarray(keep,dtype='i8'))
            prev=each(cur,ix)
            pub=each(pub,ix)
            live=live[keep]
            if target==10000:
                epoch+=1
                old_pi=pi[keep].copy();old_u=u[keep].copy()
                goal=10000
            else:goal=512 if target==128 else min(10000,2*target)
        assert all(z['a'] in m and (z['sims'] or z['proof'] or len(m)==1) for z,m in zip(out,legal))
        yield [],finished

    @torch.inference_mode()
    def continuous(self,ids,x,seats,keys,legal):
        n=len(ids)
        assert n==len(set(ids))==len(x)==len(seats)==len(keys)==len(legal)>0
        seats=np.asarray(seats,dtype='i8')
        start=now() # telemetry only
        out=[dict(kind='forced',a=int(m[0]),reason='forced',sims=0,proof=0,nodes=0,nn_nodes=0,trace=[],ns=0) for m in legal]
        adjust=np.zeros((n,180),'f')
        def scout(i):
            m=inv[legal[i]]
            prior=self.quickprior(x[i],m)
            a=int(prior.argmax())
            risk=float(np.clip(1.+np.partition(prior[m],-2)[-2]/4.,0.,1.))
            z=out[i]
            if x[i,170]>=.49:
                move,nodes,lo,hi,status=free45.prove(x[i],a,int(self.probe*(.25+.75*risk)))
                z['nodes']=int(nodes)
                if status:
                    z.update(a=int(MAP[move]),kind='proof',proof=int(status),prior=int(MAP[a]),lo=int(lo),hi=int(hi),
                             reason='proof',ns=now()-start)
                    return
            b,d,count,work,leaves,hits,complete,value=self.nnue.scout(x[i],prior,risk,.10,True)
            assert d and np.isfinite(value[m]).all()
            v=value[m]
            adjust[i,m]=np.clip((v-v.max())*(2.15 if complete else 1.35),-1.55,0.)
            z.update(depth=d,nn_nodes=count,nn_work=work,settled=bool(complete),quick=int(MAP[a]),scout=int(MAP[b]))
        active=[i for i,m in enumerate(legal) if len(m)>1]
        list(self.pool.map(scout,active))
        live=np.array([i for i in active if not out[i]['proof']],dtype='i8')
        finished={ids[i]:out[i] for i in range(n) if out[i]['proof'] or len(legal[i])==1}
        if not len(live):
            yield [],finished
            return
        for j in range(0,len(live),32):
            part=live[j:j+32]
            pack=self.g.begin(x[part],seats[part])
            selected,score,idx,_,_=self.g.finish(x[part],pack)
            for k,i in enumerate(part):
                valid=pack[k,:,1]>.5
                v=score[k,valid]-pack[k,valid,2]
                adjust[i,idx[k,valid]]+=np.clip(.8*(v-v.mean()),-1.5,1.5)
                out[i]['reply']=int(MAP[selected[k]])
        tb=self.tb
        pub=self.g.public(x[live],seats[live])
        buf=np.empty((len(live),172),'f')
        prev=None
        goal=128
        while len(live):
            if prev is None:
                tb.activate([2 if f else 1 for f in flags(x[live])])
                tb.start([ids[i] for i in live],[keys[i] for i in live],goal,0.,self.version)
                for i,prior_count in zip(live,tb.inherited47()):out[i]["inherited"]=int(prior_count)
                tb.inject(adjust[live]*self.bias)
            else:
                tb.advance43([ids[i] for i in live],goal-target)
            target=goal
            current_ids=[ids[i] for i in live]
            yield current_ids,finished
            finished={}
            tb.focus(current_ids)
            moves,pi,u,num,_=tb.snapshot43()
            moves=np.asarray(moves,dtype='i8')
            assert np.all(np.asarray(num)==target) and np.all(moves>=0)
            total=target
            np.testing.assert_allclose(pi.sum(1),1.,atol=1.e-5)
            cur=checkpoint44(pub,moves,pi,u)
            p=cur['p'].cpu().numpy()
            a=cur['a'].cpu().numpy()
            if total<2048:
                level=(128,512,1024).index(total)
                feat=encode44(pub,cur,cur if prev is None else prev,level)
                best,priorities=self.g.rank(feat)
                pr=priorities.cpu().numpy()
                rank=best.cpu().numpy()
                assert np.isfinite(pr).all()
            else:
                rank=pub['child'].argmax(1).cpu().numpy()
            chosen=moves.copy()
            if total==128:
                for j in range(0,len(live),32):
                    s=slice(j,j+32);part=live[s]
                    pack=self.g.begin(x[part],seats[part],(moves[s],pi[s],u[s]))
                    chosen[s]=self.g.finish(x[part],pack)[0]
            assert np.isfinite(p).all() and np.isfinite(u).all()
            lead=np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2]
            drift=np.abs(p-prev['p'].cpu().numpy()).sum(1)*.5 if prev is not None else np.zeros(len(live))
            keep=[]
            for k,i in enumerate(live):
                z=out[i]
                old=z['trace'][-1] if z['trace'] else None
                canonical=int(MAP[a[k]])
                changed=old is not None and old['top']!=canonical
                swing=abs(float(u[k])-old['v']) if old is not None else 0.
                disagree=bool(a[k]!=rank[k] or (total==128 and a[k]!=chosen[k]))
                close=bool(x[i,170]>=.39 and abs(x[i,91]-x[i,153])<.0125)
                priority=float(pr[k]) if total<2048 else None
                cutoff=float(self.levels[seats[i],level]) if total<2048 else None
                extend,reason,net=stopping(total,priority,cutoff,float(lead[k]),changed,disagree,float(drift[k]),swing,close,self.strength)
                z['trace'].append(dict(n=total,top=canonical,action=int(MAP[chosen[k]]),v=float(u[k]),lead=float(lead[k]),
                    drift=float(drift[k]),priority=priority,cutoff=cutoff,changed=changed,disagree=disagree,close=close,
                    net=net,decision=reason))
                if extend:keep.append(k)
                else:
                    z.update(kind='search_response' if total==128 else 'search',sims=total,
                        a=int(MAP[chosen[k]]),reason=reason,ns=now()-start)
                    assert z['a'] in legal[i]
                    finished[ids[i]]=z
            if not keep:break
            ix=tensor(np.asarray(keep,dtype='i8'))
            prev=each(cur,ix)
            pub=each(pub,ix)
            live=live[keep]
            if target>=10000:goal=target+10000
            elif target==128:goal=512
            else:goal=min(10000,2*target)
        assert all(z['a'] in m and (z['sims'] or z['proof'] or len(m)==1) for z,m in zip(out,legal))
        yield [],finished


