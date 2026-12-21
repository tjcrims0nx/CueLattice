"""Evaluate only after the final routing choices have been frozen."""
from cuelattice import *
from refine import combine
from relay6 import Model
from data7 import TEST
def score(p,y):
    return np.column_stack((-np.log(np.maximum(1.e-45,p[np.arange(len(y)),y].astype(float))),p.argmax(1)==y))
def benchmark(tag):
    net=Tiny() if tag=='s' else Large()
    memory=Memory(tag)
    base={key:np.load(OUT/(tag+'-'+key+'.npy')) for key in BACKBONES}
    gates={key:json.loads((OUT/(tag+'-'+key+'-best.json')).read_text())['chosen'] for key in BACKBONES}
    configs={key:json.loads((OUT/(tag+'-'+key+'-gate.json')).read_text()) for key in BACKBONES}
    if tag=='s':old=Model.load()
    h,x,y,k=panel(tag,'test')
    table={}
    def record(name,p):
        if not np.isfinite(p).all() or np.any(p<0):raise ArithmeticError(name)
        np.testing.assert_allclose(p.sum(1),1,atol=5e-6)
        table.setdefault(name,[]).append(score(p,y[s]))
    for start in range(0,len(y),96):
        s=slice(start,start+96)
        record('stock',softmax(h[s]@net.emb.T,axis=1))
        if tag=='s':
            zo=np.zeros((len(h[s]),512))
            for num in np.unique(k[s]):
                pick=k[s]==num
                zo[pick]=old.predict(h[s][pick],num,x[s][pick,-1],net.emb)
            record('v06',softmax(zo,axis=1))
        dist,logs=memory.distributions(x[s],k[s])
        record('fourgram',dist[3])
        for key,a in base.items():
            u=corrected(a,h[s],k[s])
            p=softmax(u@net.emb.T,axis=1)
            record(key,p)
            cols=signals(p,dist,logs,k[s])
            ps=[p,*dist]
            cfg=next(c for c in configs[key] if c['name'].startswith('constant-'))
            record(key+'-constant',combine(ps,cols,[cfg]))
            record('CueLattice' if key=='signed' else key+'-matched',combine(ps,cols,gates[key]))
    data={name:np.concatenate(v).reshape(len(TEST),330,2) for name,v in table.items()}
    np.savez_compressed(OUT/(tag+'-scores.npz'),**data)
    return data
def report(tag,data):
    idx=np.random.default_rng(6218).integers(0,len(TEST),(20000,len(TEST)))
    report={}
    for key,a in data.items():
        loss,acc=a.mean((0,1))
        diff=(data['CueLattice']-a).mean(1)
        ci=np.quantile(diff[idx].mean(1),[.025,.975],axis=0)
        report[key]=dict(nll=float(loss),accuracy=float(acc),hits=int(a[...,1].sum()),book=a.mean(1).tolist(),
            delta=diff.mean(0).tolist(),ci=ci.tolist(),wins=[int((diff[:,0]<0).sum()),int((diff[:,1]>0).sum())])
        print(tag,key,round(loss,5),round(100*acc,3),int(a[...,1].sum()),np.round(ci[:,0],4),flush=True)
    (OUT/(tag+'-summary.json')).write_text(json.dumps(report,indent=1))
if __name__=='__main__':
    for tag in ('s','l'):report(tag,benchmark(tag))
