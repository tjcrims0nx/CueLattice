from data7 import *
from cuelattice import CueLattice,OUT
from time import perf_counter_ns
def timing(tag):
    m=CueLattice(tag)
    rows=tokens(tag,'test')
    rng=np.random.default_rng(61901)
    runs={'stock':[],'CueLattice':[]}
    for rep in range(6):
        totals={k:0. for k in runs}
        for k in rng.permutation([8,16,32,40]):
            batch=rows[:,int(k)-8,40-k:40]
            ids=np.column_stack([np.ones(8,dtype=int),batch])
            from scipy.special import softmax
            for kind in rng.permutation(list(runs)):
                start=perf_counter_ns()
                if kind=='stock':p=softmax(m.net.forward(ids)[:,-1]@m.net.emb.T,axis=1)
                else:p=m.forward(batch)
                totals[kind]+=(perf_counter_ns()-start)/4e6
                assert np.isfinite(p).all()
        if rep:
            for key,val in totals.items():runs[key].append(val)
    return dict(milliseconds=runs,medians={k:float(np.median(v)) for k,v in runs.items()})
if __name__=='__main__':
    stats={tag:timing(tag) for tag in ['s','l']}
    (OUT/'runtime.json').write_text(json.dumps(stats,indent=2))
    print([s['medians'] for s in stats.values()])
