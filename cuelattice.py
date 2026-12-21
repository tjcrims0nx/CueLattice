"""CueLattice probability stack. One transformer pass, then a suffix lookup and a gate."""
from data7 import np,json,ROOT,CACHE,Tiny,Large
from neural7 import OUT,interpolate,panel
from memory7 import Memory
from scipy.special import softmax
from scipy.optimize import minimize
from pathlib import Path
BACKBONES=('temperature','direct','signed')
def corrected(base,h,k):
    aug=np.column_stack([h,np.ones(len(h),dtype='f')])
    x=np.empty_like(h)
    for ki in np.unique(k):
        rows=k==ki
        x[rows]=aug[rows]@interpolate(base,ki)
    return x

def signals(p,dist,logs,k):
    # Query-dependent statistics. All computations exclude the target.
    best=p.argmax(1)
    top=p.max(1)
    mem=dist[-2]
    local=dist[-1]
    idx=np.arange(len(k))
    entropy=-(p*np.log(np.maximum(p,1e-35))).sum(1)
    basic=np.column_stack((np.ones(len(k)),np.log(k/16),entropy/4,top,logs/6))
    agreement=np.column_stack((mem.max(1),mem[idx,best],local[idx,best],
                                (best==mem.argmax(1)).astype(float),p[idx,mem.argmax(1)]))
    small=np.column_stack((basic,agreement))
    cross=(basic[:,2:4,None]*agreement[:,None,:]).reshape(len(k),-1)
    return np.column_stack((small,cross,small[:,1:]**2))
def router(z,x,k,memory):
    p=softmax(z,axis=1)
    dist,logs=memory.distributions(x,k)
    return [p,*dist],signals(p,dist,logs,k)

def train_gate(targets,features,experts,width,reg):
    probs=targets[:,experts].astype(float)
    n,m=probs.shape
    x=features[:,:width]
    def objective(flat):
        w=flat.reshape(width,m)
        a=softmax(x@w,axis=1)
        total=np.maximum((a*probs).sum(1,keepdims=True),1e-45)
        cost=-np.log(total).mean()+reg*.5*(flat@flat)
        grad=x.T@(a-a*probs/total)/n
        return cost,grad.ravel()+reg*flat
    fit=minimize(objective,np.zeros(width*m),method='L-BFGS-B',jac=True,options=dict(maxiter=1600,ftol=1.e-8,gtol=5.e-6))
    if not fit.success:raise ArithmeticError(fit.message)
    return dict(experts=experts,width=width,reg=reg,weights=fit.x.reshape(width,m).tolist())

def grid():
    # Neural, unigram, bigram, trigram, 4-gram and recency copy.
    for i in range(1,6):yield 'constant-'+str(i),list(range(i+1)),1,1.e-5
    for width in (7,12,33):
        for penalty in (.01,.001,.0001,.00001):
            yield f'gate-{width}-{penalty}',list(range(6)),width,penalty
    for i in (2,3,4):
        yield f'no-copy-{i}',list(range(i+1)),12,.0001

def design(tag,group,net,mem,bases):
    h,x,y,k=panel(tag,group)
    take=np.arange(len(k))%330>=66 if group=='dev' else np.ones(len(k),bool)
    h,x,y,k=h[take],x[take],y[take],k[take]
    ret={key:([],[]) for key in bases}
    for start in range(0,len(k),128):
        s=slice(start,start+128)
        dist,logs=mem.distributions(x[s],k[s])
        for key,base in bases.items():
            p=softmax(corrected(base,h[s],k[s])@net.emb.T,axis=1)
            cols=signals(p,dist,logs,k[s])
            ret[key][0].append(np.stack([q[np.arange(len(p)),y[s]] for q in [p,*dist]],axis=1))
            ret[key][1].append(cols)
    return {name:(np.concatenate(a),np.concatenate(b)) for name,(a,b) in ret.items()}

def fit(tag):
    net=Tiny() if tag=='s' else Large()
    memory=Memory(tag)
    bases={name:np.load(OUT/(tag+'-'+name+'.npy')) for name in BACKBONES}
    train=design(tag,'dev',net,memory,bases)
    selection=design(tag,'select',net,memory,bases)
    for key in bases:
        targets,features=selection[key]
        configs=[]
        for label,indices,width,reg in grid():
            cfg=train_gate(*train[key],indices,width,reg)
            weights=softmax(features[:,:width]@np.array(cfg['weights']),axis=1)
            nll=-np.log((weights*targets[:,indices]).sum(1)).mean()
            configs.append(dict(cfg,name=label,nll=float(nll)))
        configs.sort(key=lambda v:v['nll'])
        print(tag,key,[(c['name'],round(c['nll'],6)) for c in configs[:5]],flush=True)
        (OUT/(tag+'-'+key+'-gate.json')).write_text(json.dumps(configs,indent=1))
        inputs={f'{a}_{n}':v for a,d in [('dev',train),('select',selection)] for n,v in zip(['p','x'],d[key])}
        np.savez_compressed(CACHE/(tag+'-'+key+'-routing.npz'),**inputs)
class CueLattice:
    def __init__(self,tag='s',backbone='signed'):
        if tag not in ('s','l') or backbone not in BACKBONES:raise ValueError('Unknown model')
        self.net=Tiny() if tag=='s' else Large()
        self.mem=Memory(tag)
        self.matrix=np.load(OUT/(tag+'-'+backbone+'.npy'),allow_pickle=False)
        self.config=json.loads((OUT/(tag+'-'+backbone+'-best.json')).read_text())['chosen']
    def forward(self,content):
        x=np.asarray(content)
        if x.ndim!=2 or x.dtype.kind not in 'iu' or not x.size or not 8<=x.shape[1]<=40 or x.min()<0 or x.max()>=len(self.net.emb):raise ValueError('Use a batch of 8–40 content token IDs per row')
        x=x.astype('int64',copy=False)
        n,t=x.shape
        k=np.full(n,t)
        h=self.net.forward(np.column_stack([np.ones(n,dtype=int),x.astype(int)]))[:,-1]
        z=corrected(self.matrix,h,k)@self.net.emb.T
        ps,cols=router(z,x,k,self.mem)
        from refine import combine
        return combine(ps,cols,self.config)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as pool:list(pool.map(fit,("s","l")))
