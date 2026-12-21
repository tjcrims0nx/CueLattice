"""Test the kernel intervention using CueLattice's decision to leave a row alone."""
from pathlib import Path
import sys
import json
import numpy as np
from benchmark_ablation import Tiny, Large
from evaluate import complete, data, retention
from compare import alternatives, load, BUDGET
from chord import Chord
from bounds import limit


def run(tag, net, root):
    f = load(root / f'audit-{tag}-1.npz')
    w, p, c = f['w'], f['fit'], f['fit_ctrl']
    np.testing.assert_array_equal(net.w2[1], w)
    gate = Chord.fit(p, c).localize()
    direct = next(fn for k, a, fn in alternatives(p, c) if k == 'kernel' and a == .2)
    stock = net.w2
    seen = set(map(tuple, data(f'{tag}-audit-tokens.npz').reshape(-1, 41)))
    for name, fn, source in [('retention', retention, 'retention'), ('completion', complete, 'confirm')]:
        blocks = data(f'{tag}-{source}.npz')
        keys = set(map(tuple, blocks.reshape(-1, 41)))
        if seen & keys:
            raise ValueError('Overlapping source block')
        seen.update(keys)
        worst = {}
        def hook(label):
            worst[label] = 0.

            def correction(x):
                z = x.reshape(-1, x.shape[-1]).astype(float)
                move = limit(z, direct(z), w, BUDGET) @ w.T
                if label == 'gated':
                    active = np.any(gate.bounded(z, w, BUDGET) != z, axis=1)
                    move[~active] = 0.
                ratio = np.linalg.norm(move, axis=1)/np.maximum(np.linalg.norm(z@w.T, axis=1), 1e-30)
                if not np.isfinite(ratio).all() or ratio.max() > BUDGET+1e-10:
                    raise ArithmeticError('Output drift')
                worst[label] = max(worst[label], float(ratio.max()))
                return move.reshape(*x.shape[:-1], len(w))

            return correction

        result = fn(net, {label: hook(label) for label in ('gated', 'kernel')}, blocks)
        if net.w2 is not stock:
            raise RuntimeError('Projection not restored')
        print(json.dumps(dict(tag=tag, worst=worst, **{name:result}), allow_nan=False), flush=True)


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        run(tag, cls(), Path(sys.argv[1]))
