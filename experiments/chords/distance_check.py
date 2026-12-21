"""Locked lag-one fit, new cue delays and a size-independent comparison."""
from trajectories import windows, trace, data, Tiny, Large
from specificity import audit
import numpy as np
import json


def check(tag, net):
    train = windows(net, data(f'{tag}-audit-tokens.npz')[:4])
    p, c = trace(net, *train)
    for panel, lags in [('fresh8', (3, 5, 6, 7)), ('test', (8, 9, 10, 11))]:
        held = windows(net, data(f'cache/{tag}-{panel}-tokens.npz')[6:], last=max(lags))
        def prefixes(pool):
            pairs, ctrl = pool
            return set(map(tuple, np.vstack((pairs[:, :, :16].reshape(-1, 16), ctrl[:, :16]))))
        if prefixes(train) & prefixes(held):
            raise ValueError('Overlapping prefix')
        a, b = trace(net, *held)
        for lag in lags:
            f = dict(w=net.w2[1].astype(float), fit=p[:, :, 0], fit_ctrl=c[:, 0],
                     test=a[:, :, lag-1], test_ctrl=b[:, lag-1])
            print(json.dumps(audit(f'{tag}-{panel}-{lag}', f), allow_nan=False), flush=True)


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        check(tag, cls())
