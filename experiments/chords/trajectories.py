"""Hold passages fixed across delays and compare three fits made from the same 64 cues."""
import json
import numpy as np
from benchmark_ablation import Tiny, Large
from evaluate import data
from bounds import compare

TRAIN = (1, 2, 4)
TEST = (1, 2, 3, 4, 5, 6, 7)


def windows(net, books, last=7):
    ids = [net.ids['.'], net.ids[',']]
    pairs, controls = [], []
    for row in books.reshape(-1, 41):
        hits = np.flatnonzero(np.isin(row[14:41-last], ids))
        if len(hits) == 1:
            start = int(hits[0])
            pair = np.tile(row[start:start+15+last], (2, 1))
            pair[:, 14] = ids
            pairs.append(pair)
        elif not len(hits):
            controls.append(row[:15+last])
    if min(len(pairs), len(controls)) < 64:
        raise ValueError('Insufficient windows')
    return np.array(pairs[:64]), np.array(controls[:64])


def trace(net, p, c):
    last = p.shape[-1]-15
    w = net.w2
    saved = []

    class Tap:
        __array_priority__ = 1000

        @property
        def T(self):
            return self

        def __rmatmul__(self, value):
            # The prepended BOS shifts the cue to index 15.
            saved.append(value[:, 16:16+last].copy())
            return value @ w[1].T

    class Layers:
        def __getitem__(self, index):
            return Tap() if index == 1 else w[index]

    x = np.vstack((p.reshape(-1, p.shape[-1]), c))
    net.w2 = Layers()
    try:
        for batch in np.split(x, 6):
            net.forward(np.column_stack((np.ones(len(batch), dtype=int), batch)))
    finally:
        net.w2 = w
    z = np.concatenate(saved).astype(float)
    if z.shape != (192, last, w[1].shape[1]):
        raise ValueError('Unexpected activation dimensions')
    return z[:128].reshape(64, 2, last, -1), z[128:]


def fit_data(pairs, ctrl):
    idx = np.array(TRAIN)-1
    a = np.arange(len(pairs))
    yield 'one', pairs[:, :, 0], ctrl[:, 0]
    yield 'interleaved', pairs[a, :, idx[a % len(idx)]], ctrl[a, idx[a % len(idx)]]
    yield 'averaged', pairs[:, :, idx].mean(2), ctrl[:, idx].mean(1)


def study(tag, net):
    fit = windows(net, data(f'{tag}-audit-tokens.npz')[:4])
    test = windows(net, data(f'cache/{tag}-fresh8-tokens.npz')[6:])
    def prefixes(group):
        return set(map(tuple, np.vstack((group[0].reshape(-1, 22), group[1]))[:, :16]))
    if prefixes(fit) & prefixes(test):
        raise ValueError('Repeated prefix')
    p, c = trace(net, *fit)
    q, z = trace(net, *test)
    for mode, x, y in fit_data(p, c):
        for lag in TEST:
            inputs = dict(w=net.w2[1].astype(float), fit=x, fit_ctrl=y,
                          test=q[:, :, lag-1], test_ctrl=z[:, lag-1])
            result = compare(f'{tag}-{mode}-{lag}', inputs)
            result.update(tag=tag, mode=mode, lag=lag)
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        study(tag, cls())
