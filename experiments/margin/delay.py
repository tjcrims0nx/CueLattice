"""Stress the activation gate by keeping the final token identical across pairs."""
from benchmark_ablation import Tiny, Large, capture, measure, select
from evaluate import data
from intervention import fit
import numpy as np
import json


def delayed(net, blocks):
    a, b = net.ids['.'], net.ids[',']
    pairs, controls = [], []
    for row in blocks.reshape(-1, 41):
        hits = np.flatnonzero(np.isin(row[14:-1], (a, b)))
        if not len(hits):
            controls.append(row[-16:])
            continue
        j = int(hits[0])
        pair = np.tile(row[j:j + 16], (2, 1))
        pair[:, -2] = [a, b]
        pairs.append(pair)
    return np.array(pairs[:64]), np.array(controls[:64])


def run(tag, net):
    books = data(f'{tag}-audit-tokens.npz')
    w = net.w2[1]
    samples = [delayed(net, x) for x in (books[:4], books[4:6], books[6:])]
    seen = set()
    for pairs, controls in samples:
        np.testing.assert_array_equal(pairs[:, 0, -1], pairs[:, 1, -1])
        keys = set(map(tuple, np.vstack([pairs.reshape(-1, 16), controls])))
        if seen & keys:
            raise ValueError('Shared contexts')
        seen.update(keys)
    train, valid, test = [capture(net, *sample) for sample in samples]
    result = dict(tag=tag, pairs=[len(p) for p, _ in samples])
    static, _ = select(w, *train, *valid, strength=.15)
    if static is not None:
        result['static'] = measure(w, static.apply(w, .15), *test)
    else:
        result['static'] = 'Rejected on validation'
    try:
        edit = fit(w, *train, np.ones(len(train[0])))
    except ValueError as exc:
        result['uniform'] = str(exc)
        return result
    p, c = test
    a, b = p[:, 0].astype(float), p[:, 1].astype(float)
    y = (a-b).mean(0) @ w.T
    result['uniform'] = dict(
        remaining=np.linalg.norm(y-(edit(a)-edit(b)).mean(0))/np.linalg.norm(y),
        control=np.linalg.norm(edit(c))/np.linalg.norm(c @ w.T),
        reference=np.linalg.norm(edit(b))/np.linalg.norm(b @ w.T),
        coverage=np.mean(edit.amount(a) > 0))
    return result


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        print(json.dumps(run(tag, cls()), allow_nan=False), flush=True)
