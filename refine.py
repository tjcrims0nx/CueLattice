"""Extend the search without using confirmation labels. Compare six further routing families."""
from cuelattice import *
from concurrent.futures import ProcessPoolExecutor
def expand(x,family):
    if family=='classic':return x
    u=x[:,1:12]
    if family=='hinge':return np.column_stack([x[:,:12],*[np.maximum(0,u-k) for k in (.1,.5,.9)]])
    if family=='pair':
        i,j=np.triu_indices(11)
        return np.column_stack([x[:,:12],u[:,i]*u[:,j]])
    if family=='log':
        return np.column_stack([x[:,:12],np.log(.005+np.maximum(0,u[:,1:]))/3])
    if family=='cubic':return np.column_stack([x,u**3])
    if family=='threshold':return np.column_stack([x[:,:12],*[1.*(u>k) for k in (.01,.2,.7)]])
    raise ValueError(family)
def rates(x,c):
    w=np.array(c['weights'])
    return softmax(expand(x,c.get('family','classic'))[:,:len(w)]@w,axis=1)
def combine(ps,x,config):
    # Sum router weights first, keeping only one vocabulary-sized accumulator.
    weights=np.zeros((len(x),len(ps)))
    for c in config:
        weights[:,c['experts']]+=rates(x,c)
    out=sum(weights[:,j,None]*p for j,p in enumerate(ps) if weights[:,j].any())
    return out/out.sum(1,keepdims=True)
def search(arg):
    tag,key=arg
    stem=tag+'-'+key
    with np.load(CACHE/(stem+'-routing.npz')) as f:
        tp,tx,sp,sx=[f[name].astype(float) for name in ['dev_p','dev_x','select_p','select_x']]
    cfg=json.loads((OUT/(stem+'-gate.json')).read_text())
    trials=[]
    def register(family,group):
        p=sum((rates(sx,c)*sp[:,c['experts']]).sum(1) for c in group)/len(group)
        trials.append((float(-np.log(p).mean()),family,group))
    for c in cfg:register(c['name'],[c])
    for fam in ['log','hinge','pair','cubic','threshold']:
        x=expand(tx,fam)
        for reg in (.01,.001,.0001):
            c=train_gate(tp,x,list(range(6)),x.shape[1],reg)
            c.update(family=fam,name=fam+'-'+str(reg))
            register(c['name'],[c])
    ranked=sorted(trials,key=lambda row:row[0])
    for size in [2,3,5,8,12,20]:
        register('ensemble-'+str(size),[row[2][0] for row in ranked[:size]])
    win=min(trials,key=lambda row:row[0])
    report=dict(name=win[1],loss=win[0],candidates=[(n,v) for v,n,_ in trials],chosen=win[2])
    (OUT/(stem+'-best.json')).write_text(json.dumps(report,indent=1))
    print(stem,win[1],win[0],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p:list(p.map(search,[(t,b) for t in ('s','l') for b in BACKBONES]))
