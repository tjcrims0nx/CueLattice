"""Natural punctuation contrast as a mechanical test. No refusal data."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import log_softmax
from larger import Tiny,Large
from abliterate import paired_edit
from selective import select,measure

ROOT = Path(__file__).resolve().parent


def windows(net,books):
    a,b = (net.ids[key] for key in ('.',','))
    pools = [defaultdict(list),defaultdict(list)]
    control = []
    for block in books.reshape(-1,41):
        for i in range(15,41):
            if block[i] in (a,b):
                pools[int(block[i]==b)][int(block[i-1])].append(block[i-15:i+1])
                break
        else:
            control.append(block[-16:])
    pairs = [pair for key in sorted(pools[0]) for pair in zip(pools[0][key],pools[1][key])]
    rng = np.random.default_rng(2301)
    rng.shuffle(pairs)
    rng.shuffle(control)
    if min(len(pairs),len(control)) < 8:
        raise ValueError("Insufficient natural contrasts")
    return np.array(pairs[:96]),np.array(control[:128])


def capture(net,pairs,controls):
    x = np.vstack([pairs.reshape(-1,16),controls])
    w = net.w2
    seen = []
    class Probe:
        def __getitem__(self,i):
            if i!=1:
                return w[i]
            class Projection:
                __array_priority__ = 1000
                @property
                def T(self):
                    return self
                def __rmatmul__(self,value):
                    seen.append(value[:,-1].copy())
                    return value @ w[1].T
            return Projection()
    net.w2 = Probe()
    try:
        for i in range(0,len(x),32):
            block = x[i:i+32]
            net.forward(np.column_stack((np.ones(len(block),dtype=int),block)))
    finally:
        net.w2 = w
    z = np.concatenate(seen)
    assert len(z)==len(x)
    return z[:2*len(pairs)].reshape(len(pairs),2,-1),z[2*len(pairs):]


def downstream(net,rows,weight):
    saved = net.w2
    net.w2 = saved.copy()
    net.w2[1] = weight
    try:
        out = []
        for start in range(0,len(rows),32):
            block = rows[start:start+32]
            h = net.forward(np.column_stack((np.ones(len(block),int),block)))[:,-1]
            out.append(log_softmax((h@net.emb.T).astype(float),axis=1))
        return np.concatenate(out)
    finally:
        net.w2 = saved


def run(tag,net,sample):
    with np.load((ROOT if sample=='audit' else ROOT/'cache')/(tag+'-'+sample+'-tokens.npz')) as src:
        books = src['x']
    raw = [windows(net,group) for group in (books[:4],books[4:6],books[6:])]
    keys = [set(map(tuple,np.vstack([p.reshape(-1,16),c]))) for p,c in raw]
    assert not any(keys[i]&keys[j] for i in range(3) for j in range(i))
    train,valid,test = [capture(net,*rows) for rows in raw]
    w = net.w2[1]
    out = dict(pairs=[len(p) for p,c in raw],controls=[len(c) for p,c in raw])
    original = downstream(net,raw[-1][1],w)
    def record(name,new_weight):
        result = measure(w,new_weight,*test)
        changed = downstream(net,raw[-1][1],new_weight)
        kl = (np.exp(original)*(original-changed)).sum(1)
        result.update(control_kl=float(kl.mean()),control_kl_p95=float(np.quantile(kl,.95)),
                      top_changed=int(np.sum(original.argmax(1)!=changed.argmax(1))))
        out[name] = result
    for method in ['orthogonal','paired']:
        e = paired_edit(w,*train,method)
        record(method,e.apply(w))
    # Reference-preserving ablation under a Euclidean metric.
    delta = (train[0][:,0].astype(float)-train[0][:,1]).mean(0)
    anchor = train[0][:,1].astype(float).mean(0)
    axis = delta - anchor * (delta @ anchor)/(anchor @ anchor)
    simple = (w - np.outer(w@delta,axis/(axis@delta))).astype(w.dtype)
    record('anchor',simple)
    for method,tolerance in [('strict',0.),('selective',.01)]:
        patch,search = select(w,*train,*valid,tolerance=tolerance)
        if method=='selective':
            out['search'] = search
        out[method+'_index'] = search['selected']
        if patch is None:
            out[method] = None
        else:
            cfg = search['trials'][search['selected']]
            record(method,patch.apply(w,cfg['strength']))
    np.testing.assert_array_equal(downstream(net,raw[-1][1],w),original)
    return out


if __name__=='__main__':
    result = {}
    for tag,cls in [('s',Tiny),('l',Large)]:
        model = cls()
        result[tag] = {panel:run(tag,model,panel) for panel in ('test','fresh8','audit')}
    print(json.dumps(result,indent=2))
