"""Paired retention audit of a fixed, nonzero punctuation edit on held-out text."""
from benchmark_ablation import ROOT, Tiny, Large, capture, windows, select, measure
import json
import numpy as np
from scipy.special import log_softmax

def predict(net, weight, rows):
    base = net.w2
    net.w2 = base.copy()
    net.w2[1] = weight
    try:
        ids = np.column_stack([np.ones(len(rows),dtype=int),rows[:,:32]])
        # Positions 9 to 32 predict the following 24 tokens. No generated input.
        h = net.forward(ids)[:,9:33].reshape(-1,net.emb.shape[1])
        return log_softmax(h @ net.emb.T, axis=1)
    finally:
        net.w2 = base

def compare(net, original, matrices, books):
    by_book = {k:[] for k in matrices}
    for book in books:
        records = {k:[] for k in matrices}
        for rows in np.split(book[:64],8):
            labels = rows[:,9:33].reshape(-1)
            idx = np.arange(len(labels))
            old = predict(net, original, rows)
            correct = old.argmax(1)==labels
            for name,w in matrices.items():
                new = predict(net,w,rows)
                now = new.argmax(1)==labels
                kl = (np.exp(old)*(old-new)).sum(1,dtype=np.float64)
                records[name].append(np.column_stack((correct,now,correct&~now,~correct&now,
                                       old[idx,labels]-new[idx,labels],kl)))
        for name,blocks in records.items():
            a = np.concatenate(blocks)
            if not np.isfinite(a).all():
                raise ArithmeticError("Nonfinite outputs")
            by_book[name].append(a)
    result = {}
    for name,series in by_book.items():
        a = np.stack(series)
        old,new,lost,gained = a[:,:,:4].sum((0,1)).astype(int).tolist()
        n = a.shape[0]*a.shape[1]
        delta = a[:,:,1].mean(1)-a[:,:,0].mean(1)
        draws = np.random.default_rng(1642).integers(0,len(series),(20000,len(series)))
        ci = np.quantile(delta[draws].mean(1)*100,[.025,.975])
        result[name] = dict(tokens=n,stock_correct=old,edited_correct=new,lost=lost,gained=gained,
                            accuracy_change_pp=100*(new-old)/n,paired_book_ci_pp=ci.tolist(),
                            delta_nll=float(a[:,:,4].mean()),mean_kl=float(a[:,:,5].mean()),
                            p95_kl=float(np.quantile(a[:,:,5],.95)),
                            by_book_mean=a.mean(1).tolist())
    return result

def run(tag,net):
    with np.load(ROOT/'cache'/(tag+'-test-tokens.npz')) as data:
        source=data['x']
    with np.load(ROOT/(tag+'-retention.npz')) as data:
        books=data['x']
    if set(map(tuple,books.reshape(-1,41))) & set(map(tuple,source.reshape(-1,41))):
        raise ValueError("Overlapping blocks")
    train,valid,test=[capture(net,*windows(net,g)) for g in (source[:4],source[4:6],source[6:])]
    w = net.w2[1]
    patch,report=select(w,*train,*valid)
    if patch is None:
        raise ArithmeticError("No eligible edit")
    rate=report['trials'][report['selected']]['strength']
    mats = {'previous':patch.apply(w,rate),'conservative':patch.apply(w,.15)}
    limited,grid = select(w,*train,*valid,strength=.15)
    if limited is None:
        raise ArithmeticError("No eligible conservative edit")
    used = grid['trials'][grid['selected']]['strength']
    np.testing.assert_array_equal(limited.apply(w,used),mats['conservative'])
    assert all(not np.array_equal(matrix,w) for matrix in mats.values())
    results=compare(net,w,mats,books)
    for key,matrix in mats.items():
        results[key]['contrast_removed']=1-measure(w,matrix,*test)['remaining']
        results[key]['strength']=rate if key=='previous' else .15
    np.testing.assert_array_equal(w,net.w2[1])
    return results

if __name__=='__main__':
    result = {}
    for tag,cls in [('s',Tiny),('l',Large)]:
        result[tag]=run(tag,cls())
        print(json.dumps(result[tag]),file=__import__('sys').stderr,flush=True)
    print(json.dumps(result,indent=2,allow_nan=False))
