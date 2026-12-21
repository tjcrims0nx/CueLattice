"""Fit on audit lag one. Change passages and lag without changing the fitted data."""
import sys
from pathlib import Path
import json
import numpy as np
from benchmark_ablation import Tiny, Large, capture
from evaluate import data
from lagged import sample
from compare import load
from bounds import compare


def transfer(tag, net, root):
    train = load(root / f'audit-{tag}-1.npz')
    np.testing.assert_array_equal(net.w2[1], train['w'])
    fit_windows = sample(net, data(f'{tag}-audit-tokens.npz')[:4], 1)
    seen = set(map(tuple, np.vstack((fit_windows[0].reshape(-1, 16), fit_windows[1]))))
    books = data(f'cache/{tag}-fresh8-tokens.npz')[6:]
    for lag in (3, 5):
        p, c = sample(net, books, lag)
        windows = np.vstack((p.reshape(-1, 16), c))
        if seen & set(map(tuple, windows)) or not np.all((p[:, 0] != p[:, 1]).sum(1) == 1):
            raise ValueError('Overlapping windows or unexpected contrast')
        train['test'], train['test_ctrl'] = capture(net, p, c)
        result = compare(f'cross-{tag}-{lag}', train)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        transfer(tag, cls(), Path(sys.argv[1]))
