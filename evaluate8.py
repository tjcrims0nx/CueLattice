"""Evaluate fixed models from fresh hidden states. Compare by paired whole-book resampling."""
from rank8 import Calibrated, np, ROOT, json, corrected, router, combine, softmax
from neural7 import panel, OUT
from evaluate7 import score
from hashlib import sha256

def verify():
    for manifest in ['locked.sha256','locked8.sha256']:
        for row in (ROOT/manifest).read_text().splitlines():
            digest, file = row.split()
            if sha256((ROOT/file).read_bytes()).hexdigest()!=digest:
                raise ValueError('Frozen input mismatch '+file)

def summarize(scores):
    report = {}
    draws = np.random.default_rng(821).integers(0,8,size=(20000,8))
    for key,v in scores.items():
        loss, accuracy = v.mean((0,1))
        delta = (scores['v08']-v).mean(1)
        sample = delta[draws].mean(1)
        report[key] = dict(nll=float(loss),accuracy=float(accuracy),correct=int(v[:,:,1].sum()),
                           v08_minus_this_by_book=delta.tolist(),
                           loss_ci=np.quantile(sample[:,0],[.025,.975]).tolist(),
                           accuracy_ci=np.quantile(sample[:,1],[.025,.975]).tolist())
    return report

def evaluate(tag):
    verify()
    model = Calibrated(tag)
    matrix = np.load(OUT/(tag+'-direct.npy'))
    config = json.loads((OUT/(tag+'-direct-best.json')).read_text())['chosen']
    h,x,y,k = panel(tag,'fresh8')
    results = {}
    for start in range(0,len(k),64):
        s = slice(start,start+64)
        def record(key,p):
            assert np.isfinite(p).all() and (p>=0).all()
            np.testing.assert_allclose(p.sum(1),1,atol=5e-6)
            results.setdefault(key,[]).append(score(p,y[s]))
        record('stock',softmax(h[s]@model.net.emb.T,axis=1))
        ps,cols = router(corrected(matrix,h[s],k[s])@model.net.emb.T,x[s],k[s],model.mem)
        record('fourgram',ps[4])
        record('direct',combine(ps,cols,config))
        del ps
        old,new = model.predict_states(h[s],x[s],k[s])
        record('v07',old)
        record('v08',new)
    scores = {key:np.concatenate(v).reshape(8,330,2) for key,v in results.items()}
    np.savez_compressed(OUT/(tag+'-scores8.npz'),**scores)
    report = summarize(scores)
    (OUT/(tag+'-summary8.json')).write_text(json.dumps(report,indent=2)+'\n')
    for key,item in report.items():
        print(tag,key,item['correct'],round(item['nll'],6),item['loss_ci'],item['accuracy_ci'],flush=True)

if __name__=='__main__':
    for tag in 'sl':
        evaluate(tag)
