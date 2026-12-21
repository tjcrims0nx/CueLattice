"""CueLattice. Learn a signed contrast readout from paired prefixes."""
from data7 import ROOT,CACHE,np,json,tokens,Tiny,Large,LENGTHS
from signed import paired_maps,CUES
from relay6 import interpolate
from scipy.optimize import minimize
OUT=ROOT/'out'
OUT.mkdir(exist_ok=True)
def panel(tag,group):
    h=np.load(CACHE/(tag+'-'+group+'.npy'))
    x=tokens(tag,group).reshape(-1,41)
    k=np.tile(np.arange(8,41),len(x)//33)
    return h,x[:,:40],x[:,40],k

def transforms(tag,ridge):
    h=np.load(CACHE/(tag+'-fit.npy')).astype(float)
    d=h.shape[-1]
    mats=[]
    for i in range(4):
        # Last row of each block is an intercept. Last context is the unchanged anchor.
        row=np.zeros((4,d+1,d))
        if i!=3:
            w,b=paired_maps(h,i,ridge)
            row[:3]=np.concatenate([w,b[:,None,:]],axis=1)
            row[3]=row[:3][CUES[i]<0].sum(0)
        mats.append(row)
    return np.array(mats)

def hidden(h,k,maps):
    expanded=np.column_stack([h,np.ones(len(h))])
    r=np.zeros((4,*h.shape),dtype='f')
    for length in np.unique(k):
        take=k==length
        r[:,take]=expanded[take]@interpolate(maps,length)
    return r

def calibrate(tag):
    net=Tiny() if tag=='s' else Large()
    h,_,y,k=panel(tag,'dev')
    use=np.arange(len(h))%330<66
    h,y,k=h[use],y[use],k[use]
    ridges=(.01,.1,1.) if tag=='s' else (.1,1.)
    best={}
    for ridge in ridges:
        maps=transforms(tag,ridge)
        r=hidden(h,k,maps)
        x=np.stack([v@net.emb.T for v in [h,*r]])
        for name,ids in [('temperature',[0]),('direct',[0,4]),('signed',[0,1,2,3])]:
            if name=='temperature' and name in best:continue
            inputs=x[ids].reshape(len(ids),-1)
            def obj(t):
                p=(t.astype('f')@inputs).reshape(len(y),-1)
                p-=p.max(1,keepdims=True)
                target=p[np.arange(len(y)),y].copy()
                np.exp(p,out=p)
                den=p.sum(1)
                nll=(np.log(den)-target).mean(dtype=float)
                p/=den[:,None]
                p[np.arange(len(y)),y]-=1
                return nll,(inputs@p.ravel()).astype(float)/len(y)
            res=minimize(obj,[.65]+[.2]*(len(ids)-1),method='L-BFGS-B',jac=True,
                         bounds=[(.25,1.5)]+[(0.,1.2)]*(len(ids)-1),options={'ftol':1e-6,'gtol':1e-5})
            if not np.isfinite(res.fun):raise ArithmeticError()
            if name not in best or res.fun<best[name]['nll']:
                coef=np.zeros(5)
                coef[ids]=res.x
                best[name]=dict(nll=float(res.fun),ridge=ridge,coef=coef.tolist(),success=bool(res.success))
            print(tag,ridge,name,res.success,res.fun,res.x,flush=True)
            del inputs
        del x
    (OUT/(tag+'-neural.json')).write_text(json.dumps(best,indent=2))
    for key,cfg in best.items():
        coef=np.array(cfg['coef'])
        m=np.einsum('a,kaij->kij',coef[1:],transforms(tag,cfg['ridge']))
        m[:,:-1]+=np.eye(h.shape[-1])*coef[0]
        np.save(OUT/(tag+'-'+key+'.npy'),m.astype('f'))
if __name__=='__main__':
    for tag in ('s','l'):calibrate(tag)
