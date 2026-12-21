"""Stop refinement after two consecutive gains below 0.001 nat or four rounds."""
from refine import *
def tune(arg):
    tag,key=arg
    stem=tag+'-'+key
    path=OUT/(stem+'-best.json')
    base=OUT/(stem+'-search.json')
    if not base.exists():base.write_bytes(path.read_bytes())
    info=json.loads(base.read_text())
    with np.load(CACHE/(stem+'-routing.npz')) as f:
        tp,tx,sp,sx=[f[name].astype(float) for name in ['dev_p','dev_x','select_p','select_x']]
    def quality(group):
        p=sum((rates(sx,c)*sp[:,c['experts']]).sum(1) for c in group)/len(group)
        return float(-np.log(p).mean())
    pool=list(info['chosen'])
    stale=0
    trail=[]
    for r in range(1,5):
        prev=info['loss']
        mode=info['chosen'][0]
        family=mode.get('family','classic')
        width=mode['width']
        # Explore adjacent regularization levels and add one lower-cost gate family.
        candidates=[]
        for kind,w in [(family,width),('classic',12 if width!=12 else 7)]:
            for step in [-1,1]:
                penalty=mode['reg']*10**(step*2**(-r))
                x=expand(tx,kind)
                c=train_gate(tp,x,list(range(6)),w,penalty)
                c.update(name=f'{kind}-{w}-{penalty:.8g}',family=kind)
                pool.append(c)
                candidates.append([c])
        pool.sort(key=lambda c:quality([c]))
        for size in range(2,min(10,len(pool))+1):candidates.append(pool[:size])
        for group in candidates:
            loss=quality(group)
            name=' + '.join(c['name'] for c in group)
            info['candidates'].append([name,loss])
            if loss<info['loss']:
                info.update(chosen=list(group),loss=loss,name=name)
        gain=prev-info['loss']
        stale=stale+1 if gain<.001 else 0
        trail.append(dict(round=r,nll=info['loss'],gain=gain))
        if stale>=2:break
    info['trail']=trail
    path.write_text(json.dumps(info,indent=1))
    print(stem,info['loss'],[round(x['gain'],6) for x in trail],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(tune,[(t,b) for t in ('s','l') for b in BACKBONES]))
