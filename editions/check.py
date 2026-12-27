"""Recalculate each published result and test the portable weights offline."""
from editions_common import *
import csv,hashlib

def check():
    if not __debug__:raise RuntimeError('Use the normal Python interpreter without -O')
    torch.set_num_threads(1)
    for name in versions():
        cfg=config(name)
        net=Leaf(cfg)
        assert hashlib.sha256((net.folder/'weights.pt').read_bytes()).hexdigest()==cfg['graph_sha256']
        net.check()
        for key,expected in cfg['evaluations'].items():
            with (BASE/'versions'/name/(key+'.csv')).open(encoding='utf8',newline='') as f:
                games=list(csv.DictReader(f))
            assert len(games)==2*(expected['last']-expected['first']+1)
            results=[]
            for i,g in enumerate(games):
                assert (int(g['seed']),int(g['seat']))==(expected['first']+i//2,i%2)
                student=(int(g['score']),int(g['rows']))
                other=(int(g['opponent_score']),int(g['opponent_rows']))
                result=int(student>other)-int(student<other)
                assert result==int(g['result'])
                results.append(result)
            w,d,l=map(results.count,[1,0,-1])
            assert [w,d,l]==expected['wdl']
            assert w/len(games)==expected['strict'] and (w+.5*d)/len(games)==expected['points']
            assert [results[i::2].count(1) for i in (0,1)]==expected['wins_by_seat']
            print(name,key,w,d,l,'%.2f%%'%(100*w/len(games)))
if __name__=='__main__':check()
