"""One-token delay applied to real two-token completions after periods and commas."""
import json
from dataclasses import replace
from benchmark_ablation import Tiny, Large, capture
from evaluate import data, complete
from intervention import fit, intervene
from lagged import Lagged, delayed
import numpy as np


def run(tag, net):
    train = data(f'{tag}-audit-tokens.npz')[:4]
    pool = data(f'cache/{tag}-fresh8-tokens.npz')
    if set(map(tuple, train.reshape(-1, 41))) & set(map(tuple, pool.reshape(-1, 41))):
        raise ValueError('Overlapping source blocks')
    w = net.w2[1]
    p, c = delayed(net, train)
    late, controls = capture(net, p, c)
    history = []

    def record(x):
        history.append(x[:, -2].copy())
        return np.zeros((*x.shape[:-1], len(w)), dtype=x.dtype)

    with intervene(net, record):
        capture_rows = np.vstack((p.reshape(-1, 16), c))
        for start in range(0, len(capture_rows), 32):
            seq = capture_rows[start:start + 32]
            net.forward(np.column_stack((np.ones(len(seq), int), seq)))
    z = np.concatenate(history)
    early = z[:2*len(p)].reshape(len(p), 2, -1)
    costs = np.ones(len(p))
    current = fit(w, late, controls, costs)
    trigger = fit(w, early, z[2*len(p):], costs)
    models = dict(immediate=current, delayed=Lagged(replace(trigger, write=current.write), 1))
    result = dict(tag=tag)
    seen = set(map(tuple, np.vstack((p.reshape(-1, 16), c))))
    for symbol in ('.', ','):
        batch = []
        for book in pool:
            rows = []
            for row in book:
                hits = np.flatnonzero(row[14:38] == net.ids[symbol])
                if not len(hits):
                    continue
                j = int(hits[0])
                context = tuple(row[j:j+16])
                if context in seen:
                    continue
                seen.add(context)
                rows.append(row[j:j+18])
                if len(rows) == 16:
                    break
            if len(rows) != 16:
                raise ValueError('Insufficient test contexts')
            batch.append(rows)
        result[symbol] = complete(net, models, np.asarray(batch))
    return result


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        print(json.dumps(run(tag, cls()), allow_nan=False), flush=True)
