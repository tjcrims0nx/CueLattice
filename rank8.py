"""Candidate calibration for CueLattice. Unlisted tokens share one offset of zero."""
from cuelattice import CueLattice, corrected, router, np, json, ROOT
from refine import combine
from scipy.special import softmax

def candidates(ps, base, x, k, cols):
    ids = np.argpartition(-base, 63, axis=1)[:, :64]
    row = np.arange(len(ids))[:, None]
    mass = base[row, ids]
    # Ratios are centered at the routed prediction, with bounded influence.
    ratio = [np.clip(np.log((p[row, ids]+1e-12)/(mass+1e-12)), -8, 8)/3 for p in ps[:5]]
    local = ps[5][row, ids]
    recent = (ids[:, :, None] == x[:, None, ::-1])
    lag = np.arange(x.shape[1])[None, None, :]
    recency = np.max(recent * (lag < k[:, None, None]) * np.exp(-lag/5), axis=2)
    feats = [np.ones_like(mass), np.log(mass+1e-30)/5, np.sqrt(mass), *ratio,
             (local > 0).astype(float), np.sqrt(local), recency]
    core = np.stack(feats, axis=2)
    # Match strength, disagreement and context-specific evidence.
    extra = np.stack([v*v for v in ratio] + [ratio[0]*v for v in ratio[1:]] +
                     [np.minimum(ratio[0], ratio[-1]), ratio[1]*(local>0)], axis=2)
    interactions = (core[:, :, 3:][:, :, :, None]*cols[:, None, None, 1:7]).reshape(*mass.shape,-1)
    return ids, mass, np.concatenate([core,extra,interactions],axis=2)

def apply(base, ids, features, weights):
    if not len(weights):
        return base
    out = base.copy()
    out[np.arange(len(ids))[:,None],ids] *= np.exp(features[:,:,:len(weights)] @ weights)
    return out/out.sum(axis=1, keepdims=True)

class Calibrated(CueLattice):
    def __init__(self, tag='s'):
        super().__init__(tag)
        cfg = json.loads((ROOT/'models'/(tag+'-rank.json')).read_text())
        self.weights = np.array(cfg['weights'])

    def predict_states(self, h, x, k):
        ps, cols = router(corrected(self.matrix,h,k) @ self.net.emb.T,x,k,self.mem)
        base = combine(ps,cols,self.config)
        ids, _, features = candidates(ps,base,x,k,cols)
        return base, apply(base,ids,features,self.weights)

    def forward(self, content):
        x = np.asarray(content)
        if (x.ndim!=2 or x.dtype.kind not in 'iu' or not x.size or
                not 8<=x.shape[1]<=40 or x.min()<0 or x.max()>=len(self.net.emb)):
            raise ValueError('Use a batch of 8–40 content token IDs per row')
        x = x.astype('int64',copy=False)
        h = self.net.forward(np.column_stack([np.ones(len(x),dtype=int),x]))[:, -1]
        return self.predict_states(h,x,np.full(len(x),x.shape[1]))[1]
