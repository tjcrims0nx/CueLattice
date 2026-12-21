"""Post-hoc diagnostic. Match the norm of each row change across three methods."""
import json
from pathlib import Path
import sys
import numpy as np
from specificity import metrics, Radial
from chord import Chord
from compare import load, alternatives, BUDGET
from bounds import limit
from trajectories import windows, trace, data, Tiny, Large


def evaluate(name, f):
    p, c, w = f['fit'], f['fit_ctrl'], f['w']
    x = np.vstack((f['test'].reshape(-1, w.shape[1]), f['test_ctrl']))
    before = x @ w.T
    direct = next(fn for k, a, fn in alternatives(p, c) if k == 'kernel' and a == .2)
    d = Chord.fit(p, c).localize()
    r = Radial.fit(p, c)
    moves = dict(direction=(x-d.bounded(x, w, BUDGET)) @ w.T,
                 radial=(x-r.bounded(x, w, BUDGET)) @ w.T,
                 kernel=limit(x, direct(x), w, BUDGET) @ w.T)
    lengths = {key: np.linalg.norm(z, axis=1) for key, z in moves.items()}
    shared = np.minimum.reduce(list(lengths.values()))
    record = dict(panel=name, active=int(np.count_nonzero(shared)), rows=len(x))
    for key, move in moves.items():
        factor = np.divide(shared, lengths[key], out=np.zeros_like(shared), where=lengths[key]>0)
        matched = move*factor[:, None]
        np.testing.assert_allclose(np.linalg.norm(matched, axis=1), shared, atol=1e-12)
        record[key] = metrics(before, before-matched, len(f['test']))
    # One extra control changes only which rows the kernel may touch.
    gate = lengths['direction'] > 0
    record['gate_rows'] = int(gate.sum())
    gated = before - gate[:, None]*moves['kernel']
    record['gated_kernel'] = metrics(before, gated, len(f['test']))
    return record


def emit(name, f):
    print(json.dumps(evaluate(name, f), allow_nan=False), flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    panels = [f'{p}-{tag}-{lag}' for p in ('audit', 'test', 'fresh8')
              for tag in ('s', 'l') for lag in (1, 2, 4)]
    panels += [f'{pair}-{tag}' for pair in ('and-the', 'of-to', 'the-a') for tag in ('l', 's')]
    for name in panels:
        emit(name, load(root / (name+'.npz')))
    for tag, cls in [('s', Tiny), ('l', Large)]:
        net = cls()
        p, c = trace(net, *windows(net, data(f'{tag}-audit-tokens.npz')[:4]))
        for panel, lags in [('fresh8', (3, 5, 6, 7)), ('test', (8, 9, 10, 11))]:
            held = windows(net, data(f'cache/{tag}-{panel}-tokens.npz')[6:], last=max(lags))
            a, b = trace(net, *held)
            for lag in lags:
                emit(f'{tag}-{panel}-{lag}', dict(w=net.w2[1].astype(float),
                     fit=p[:, :, 0], fit_ctrl=c[:, 0], test=a[:, :, lag-1], test_ctrl=b[:, lag-1]))
