"""Compare static edits on the existing punctuation panels. Run from repository root."""
from benchmark_ablation import ROOT,Tiny,Large,windows,capture,downstream
from selective import measure,select
from balanced import fit
import numpy as np
import json

def run(tag,net,sample,full=True):
    with np.load((ROOT if sample=='audit' else ROOT/'cache')/(tag+'-'+sample+'-tokens.npz')) as src:
        books=src['x']
    raw=[windows(net,b) for b in (books[:4],books[4:6],books[6:])]
    keys=[set(map(tuple,np.vstack([p.reshape(-1,16),c]))) for p,c in raw]
    if any(keys[i]&keys[j] for i in range(3) for j in range(i)):
        raise ValueError('Repeated input across partitions')
    train,valid,test=[capture(net,*rows) for rows in raw]
    w=net.w2[1]
    patch,log=select(w,*train,*valid)
    opts=[]
    for ridge in (.001,.03,1.,30.):
        try:
            e,info=fit(w,*train,ridge=ridge)
        except ValueError as exc:
            return dict(error=str(exc))
        v=measure(w,e,*valid)
        opts.append((v['remaining'],max(v['control'],v['reference']),ridge,e,info))
    ok=[o for o in opts if o[1]<=.10 and o[0]<=.9]
    pool=ok or opts
    best=min(o[0] for o in pool)
    _,_,ridge,new,info=min([o for o in pool if o[0]<=best+.01],key=lambda o:o[1])
    out=dict(ridge=ridge,accepted=bool(ok),check=info,n_controls=len(raw[2][1]),n_pairs=len(raw[2][0]))
    if full: orig=downstream(net,raw[2][1],w)
    def score(e):
        edit=e.astype(w.dtype)
        m=measure(w,edit,*test)
        a,b=w.astype(float),edit.astype(float)
        m['gram32']=float(np.linalg.norm(a@a.T-b@b.T)/np.linalg.norm(a@a.T))
        if full:
            pred=downstream(net,raw[2][1],edit)
            m['kl']=float((np.exp(orig)*(orig-pred)).sum(1).mean())
            m['flips']=int(np.sum(orig.argmax(1)!=pred.argmax(1)))
        return m
    out['candidate']=score(new)
    if patch is not None:out['selective']=score(patch.apply(w,log['trials'][log['selected']]['strength']))
    return out

if __name__=='__main__':
    for tag,cls in [('s',Tiny),('l',Large)]:
        net=cls()
        for sample in ['test','fresh8','audit']:
            print(json.dumps(dict(tag=tag,panel=sample,**run(tag,net,sample)),sort_keys=True),flush=True)
