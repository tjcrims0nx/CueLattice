"""Calibrate the shortlist on development data and select on separate books."""
from rank8 import CueLattice, corrected, router, combine, candidates, ROOT, np, json
from neural7 import panel
from scipy.optimize import minimize
from scipy.special import logsumexp

def design(model, tag, group):
    if group not in ('dev','select'):
        raise ValueError('Only development and selection data are allowed')
    h,x,y,k = panel(tag,group)
    if group=='dev':
        use = np.arange(len(k))%330 >= 66
        h,x,y,k = h[use],x[use],y[use],k[use]
    rows = []
    for start in range(0,len(k),64):
        s = slice(start,start+64)
        ps, cols = router(corrected(model.matrix,h[s],k[s]) @ model.net.emb.T,x[s],k[s],model.mem)
        base = combine(ps,cols,model.config)
        ids,p,f = candidates(ps,base,x[s],k[s],cols)
        hit = ids == y[s,None]
        rows.append((np.log(p), np.log(np.maximum(1-p.sum(1),1e-30)),
                     np.log(base[np.arange(len(ids)),y[s]]),f,(hit[:,:,None]*f).sum(1)))
    return tuple(np.concatenate(a) for a in zip(*rows))

def objective(data, width, reg):
    logp, tail, target, f, true_f = data
    mat = np.ascontiguousarray(f[:,:,:width]).reshape(-1,width)
    center = true_f[:,:width].mean(0)
    def score(w):
        logits = logp + (mat@w).reshape(logp.shape)
        z = np.logaddexp(logsumexp(logits,axis=1),tail)
        nll = (z-target).mean()-center@w
        probs = np.exp(logits-z[:,None])
        grad = probs.ravel()@mat/len(z)-center
        return float(nll+reg*(w@w)/2), grad+reg*w
    return score

def fit(tag):
    m = CueLattice(tag)
    dev, sel = [design(m,tag,g) for g in ('dev','select')]
    trials = [dict(width=0,reg=None,loss=float(-sel[2].mean()),weights=[])]
    for width in (3,11,22,70):
        score = objective(sel,width,0)
        for reg in (.03,.003,.0003,.00003):
            fit = minimize(objective(dev,width,reg),np.zeros(width),jac=True,
                           method='L-BFGS-B', options=dict(ftol=1e-10,maxiter=800))
            if not fit.success:
                raise ArithmeticError(fit.message)
            trials.append(dict(width=width,reg=reg,loss=score(fit.x)[0],weights=fit.x.tolist()))
        print(tag,width,trials[0]['loss'],min(t['loss'] for t in trials),flush=True)
    win = min(trials,key=lambda t:t['loss'])
    report = dict(win,search=[{k:v for k,v in t.items() if k!='weights'} for t in trials])
    (ROOT/'models'/(tag+'-rank.json')).write_text(json.dumps(report,indent=2)+'\n')

if __name__ == '__main__':
    for tag in ('s','l'):
        fit(tag)
