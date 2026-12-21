"""Run the frozen joint decision on the same stock models and continuation panels."""
import json
from pathlib import Path
import sys
import numpy as np
from benchmark_ablation import Tiny, Large
from evaluate import complete, data, retention
from compare import load
from selective_chord import SelectiveChord


def run(tag, net, root, mode):
    d = load(root / f'audit-{tag}-1.npz')
    np.testing.assert_array_equal(net.w2[1], d['w'])
    edit = SelectiveChord.fit(d['fit'], d['fit_ctrl'], d['w'])
    seen = set(map(tuple, data(f'{tag}-audit-tokens.npz').reshape(-1, 41)))
    stock = net.w2
    for name, fn, src in [('retention', retention, 'retention'), ('completion', complete, 'confirm')]:
        blocks = data(f'{tag}-{src}.npz')
        keys = set(map(tuple, blocks.reshape(-1, 41)))
        if seen & keys:
            raise ValueError('Overlapping source blocks')
        seen.update(keys)
        counts = [0, 0]
        worst = 0.

        def hook(x):
            nonlocal worst
            move = edit.correction(x, mode=mode)
            sizes = np.linalg.norm(move, axis=-1)
            cap = np.linalg.norm(x.astype(float) @ d['w'].T, axis=-1)
            rel = sizes/np.maximum(cap, 1e-30)
            if not np.isfinite(rel).all() or rel.max() > .005+1e-10:
                raise ArithmeticError('Budget exceeded')
            worst = max(worst, float(rel.max()))
            counts[0] += int(np.count_nonzero(sizes))
            counts[1] += sizes.size
            return move

        result = fn(net, {mode:hook}, blocks)[mode]
        if net.w2 is not stock:
            raise RuntimeError('Weights not restored')
        print(json.dumps(dict(tag=tag, active=counts[0], rows=counts[1], worst=worst,
                              **{name:result}, **({'mode':mode} if mode != 'product' else {})), allow_nan=False), flush=True)


if __name__ == '__main__':
    if sys.argv[2:] not in ([], ['--height']):
        raise SystemExit('Expected a cache directory and optional --height')
    for tag, cls in [('s', Tiny), ('l', Large)]:
        run(tag, cls(), Path(sys.argv[1]), 'height' if sys.argv[2:] else 'product')
