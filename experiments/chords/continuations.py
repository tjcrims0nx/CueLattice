"""Previously used held-out continuations. Run both the candidate and a kernel control."""
from benchmark_ablation import Tiny, Large
from evaluate import complete, data, retention
from compare import load, select
from pathlib import Path
import json
import sys
import numpy as np


def evaluate(tag, net, root):
    panel = load(root / f'audit-{tag}-1.npz')
    w = panel['w']
    np.testing.assert_array_equal(w, net.w2[1])
    choices = select(w, panel['fit'], panel['fit_ctrl'], panel['validation'], panel['validation_ctrl'])
    cases = data(f'{tag}-confirm.npz')
    text = data(f'{tag}-retention.npz')
    seen = set()
    for group in [data(f'{tag}-audit-tokens.npz'), cases, text]:
        keys = set(map(tuple, group.reshape(-1, 41)))
        if seen & keys:
            raise ValueError('Repeated source block')
        seen.update(keys)

    def hook(f):
        def correction(rows):
            movement = f(rows.reshape(-1, rows.shape[-1]))
            return (movement @ w.T).reshape(*rows.shape[:-1], w.shape[0])
        return correction

    edits = {key: hook(choices[key][-1]) for key in ('chord', 'kernel')}
    stock = net.w2
    for name, fn, blocks in [('retention', retention, text), ('completion', complete, cases)]:
        result = fn(net, edits, blocks)
        if net.w2 is not stock:
            raise RuntimeError('Projection not restored')
        print(json.dumps({'tag':tag, name:result}, allow_nan=False), flush=True)


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        evaluate(tag, cls(), Path(sys.argv[1]))
