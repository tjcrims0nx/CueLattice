"""Evaluate the complete causal rule on both original prediction tests."""
from pathlib import Path
import sys
import json
import numpy as np
from benchmark_ablation import Tiny, Large
from evaluate import retention, complete, data
from temporal import from_cache


def evaluate(tag, net, root):
    model = from_cache(root,tag)
    w = model.first.weight
    np.testing.assert_array_equal(net.w2[1], w)
    original = net.w2
    seen = set(map(tuple,data(f'{tag}-audit-tokens.npz').reshape(-1,41)))
    for name, fn, src in [('retention',retention,'retention'), ('completion',complete,'confirm')]:
        blocks = data(f'{tag}-{src}.npz')
        keys = set(map(tuple,blocks.reshape(-1,41)))
        if keys & seen:
            raise ValueError('Repeated source block')
        seen.update(keys)
        worst = 0.
        active = total = 0
        def hook(x):
            nonlocal active, total, worst
            move = model.correction(x)
            n = np.linalg.norm(move,axis=-1)
            drift = n/np.maximum(np.linalg.norm(x.astype(float)@w.T,axis=-1),1e-30)
            if not np.isfinite(drift).all() or drift.max()>.005+1e-10:
                raise ArithmeticError('Drift exceeded')
            active += int(np.count_nonzero(n))
            total += n.size
            worst = max(worst,float(drift.max()))
            return move
        result = fn(net, {'temporal':hook}, blocks)['temporal']
        if net.w2 is not original:
            raise RuntimeError('Projection not restored')
        print(json.dumps(dict(tag=tag, worst=worst, active=active, rows=total, **{name:result}),
                         allow_nan=False),flush=True)


if __name__=='__main__':
    for tag, cls in [('s',Tiny),('l',Large)]:
        evaluate(tag,cls(),Path(sys.argv[1]))
