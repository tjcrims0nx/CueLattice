"""Known-token diagnostic at the same calibration dose as the retention study."""
from benchmark_ablation import ROOT,Tiny,Large,windows,capture
from selective import measure,select
from balanced import fit
from retention_benchmark import compare
import json
import numpy as np

def run(tag,net):
    with np.load(ROOT/'cache'/(tag+'-test-tokens.npz')) as data:
        source=data['x']
    with np.load(ROOT/(tag+'-retention.npz')) as data:
        books=data['x']
    if set(map(tuple,books.reshape(-1,41))) & set(map(tuple,source.reshape(-1,41))):
        raise ValueError('Overlapping blocks')
    train,valid,test=[capture(net,*windows(net,g)) for g in (source[:4],source[4:6],source[6:])]
    w=net.w2[1]
    patch,_=select(w,*train,*valid)
    mat={'selective':patch.apply(w,.15)}
    candidate,info=fit(w,*train,strength=.15)
    mat['candidate']=candidate.astype(w.dtype)
    validation={k:measure(w,v,*valid) for k,v in mat.items()}
    metrics={k:measure(w,v,*test) for k,v in mat.items()}
    return dict(tag=tag,check=info,validation=validation,held_out=metrics,retention=compare(net,w,mat,books))

if __name__=='__main__':
    for tag,cls in [('s',Tiny),('l',Large)]:
        print(json.dumps(run(tag,cls()),sort_keys=True),flush=True)
