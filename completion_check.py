"""Run the release decision on free-running two-token completions from real books."""
from benchmark_ablation import ROOT, Tiny, Large, windows, capture, select
from capability import decide, drift, outcome
import numpy as np
import json


def logits(net,rows):
    ids = np.column_stack((np.ones(len(rows),dtype=int),rows))
    return net.forward(ids)[:,-1] @ net.emb.T


def completion_check(tag,net,confirm=False):
    with np.load(ROOT/'cache'/(tag+'-test-tokens.npz')) as data:
        b = data['x']
    sample = '-confirm.npz' if confirm else '-completion.npz'
    with np.load(ROOT/(tag+sample)) as data:
        held = data['x']
    with np.load(ROOT/(tag+'-retention.npz')) as data:
        earlier = data['x']
    keys = set(map(tuple,held.reshape(-1,41)))
    if confirm:
        with np.load(ROOT/(tag+'-completion.npz')) as data:
            assert not keys.intersection(map(tuple,data['x'].reshape(-1,41)))
    assert len(keys)==held.shape[0]*held.shape[1]
    assert not keys.intersection(map(tuple,earlier.reshape(-1,41)))
    assert not keys.intersection(map(tuple,b.reshape(-1,41)))
    train,valid = [capture(net,*windows(net,g)) for g in (b[:4],b[4:6])]
    w = net.w2
    patch,report = select(w[1],*train,*valid,strength=.11 if confirm else .15)
    if patch is None:
        raise ArithmeticError("No eligible edit")
    choice = report['trials'][report['selected']]
    alt = w.copy()
    alt[1] = patch.apply(w[1],choice['strength'])
    assert not np.array_equal(alt[1],w[1])
    measured = []
    change_count = 0
    for book,group in enumerate(held):
        for chunk,rows in enumerate(np.split(group,4)):
            prefix = rows[:,:16]
            before = logits(net,prefix)
            p = before.argmax(1)
            next_prefix = np.column_stack((prefix,p))
            more = logits(net,next_prefix)
            q = more.argmax(1)
            try:
                net.w2 = alt
                after = logits(net,prefix)
                r = after.argmax(1)
                new_more = logits(net,next_prefix)
                s = new_more.argmax(1)
                mask = r!=p
                if mask.any():
                    s[mask] = logits(net,np.column_stack((prefix[mask],r[mask]))).argmax(1)
            finally:
                net.w2 = w
            change_count += int(np.sum((p!=r)|(q!=s)))
            for j,row in enumerate(rows):
                sample = dict(id=f'{book}-{chunk}-{j}',family=str(book),category='two tokens',
                              answers=[f'{row[16]} {row[17]}'])
                kl = drift(np.stack([before[j],more[j]]),np.stack([after[j],new_more[j]]))
                measured.append(outcome(sample,f'{p[j]} {q[j]}',f'{r[j]} {s[j]}',kl))
    return dict(candidate=choice,decision=decide(measured),changed=change_count,
                restored=net.w2 is w)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--confirm',action='store_true')
    args=parser.parse_args()
    result = {}
    for tag,cls in [('s',Tiny),('l',Large)]:
        result[tag]=completion_check(tag,cls(),args.confirm)
        print(result[tag],file=__import__('sys').stderr,flush=True)
    print(json.dumps(result,indent=2,allow_nan=False))
