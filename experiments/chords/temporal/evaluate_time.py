"""Compare timing controls on identically captured, full sequences."""
import json
from pathlib import Path
import sys
import numpy as np
from temporal import from_cache
from trajectories import Tiny, Large, windows, data
from specificity import metrics

HERE = Path(__file__).resolve().parent
BUDGET = .005


def compare(model, rows, periods):
    ready = model.decisions(rows)
    prior = model.prior(rows[:,:-1].reshape(-1,rows.shape[-1]))
    prior_only = np.column_stack((np.zeros(len(rows),bool), prior.reshape(len(rows),-1)>.5))
    by_token = np.column_stack((np.zeros(len(rows),bool), periods[:,:-1]))
    yield 'temporal', model.correction(rows)
    yield 'repeat', model.transport(rows,ready,BUDGET,repeat=True)
    yield 'first_only', model.transport(rows,ready,BUDGET,follow=False)
    yield 'prior_only', model.transport(rows,prior_only,BUDGET)
    yield 'period', model.transport(rows,by_token,BUDGET)
    yield 'product', model.first.correction(rows)
    yield 'original', model.first.correction(rows,mode='previous')


def run(root, tag, net):
    model = from_cache(root,tag)
    w = model.first.weight
    np.testing.assert_array_equal(net.w2[1], w)
    previous = {i['panel']:i for i in map(json.loads,
                (HERE.parent/'selection/comparisons.jsonl').read_text().splitlines())
                if i['population']=='delay'}
    for group, horizon in [('fresh8',7),('test',11)]:
        x = np.load(root/f'{tag}-{group}.npy',allow_pickle=False).astype(float)
        p,c = windows(net,data(f'cache/{tag}-{group}-tokens.npz')[6:],horizon)
        ids = np.vstack((p.reshape(-1,p.shape[-1]),c))
        periods = np.column_stack((np.zeros(len(x),bool), ids==net.ids['.']))
        y = x @ w.T
        results = {}
        for lag in range(1,horizon+1):
            key = f'{tag}-{group}-{lag}'
            results[lag] = dict(panel=key,tag=tag,lag=lag,
                                group='delay' if key in previous else 'first' if lag==1 else 'extra')
        for name,move in compare(model,x,periods):
            for lag,r in results.items():
                j = lag+15
                out = y[:,j]
                correction = move[:,j]
                rec = metrics(out, out-correction,64)
                rec['reference'] = np.linalg.norm(correction[1:128:2])/np.linalg.norm(out[1:128:2])
                rec['active'] = [int(np.count_nonzero(np.linalg.norm(u,axis=1))) for u in
                                 (correction[:128:2],correction[1:128:2],correction[128:])]
                if rec['worst'] > BUDGET + 1e-10:
                    raise ArithmeticError('Drift exceeded')
                if r['panel'] in previous and name in ('original','product'):
                    old = previous[r['panel']]['previous' if name=='original' else name]
                    for k in ('paired','control','excess'):
                        np.testing.assert_allclose(rec[k],old[k],atol=1e-9,rtol=1e-9)
                r[name] = rec
        for r in results.values():
            print(json.dumps(r,allow_nan=False),flush=True)


if __name__=='__main__':
    for tag,cls in [('s',Tiny),('l',Large)]:
        run(Path(sys.argv[1]),tag,cls())
