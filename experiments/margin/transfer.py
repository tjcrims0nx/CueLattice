"""Counterfactual test on fixed prefixes drawn from separate books."""
from benchmark_ablation import ROOT, Tiny, Large, capture, select, measure
from intervention import fit, probe
from evaluate import data
import json
import numpy as np


def samples(net, blocks, left, right):
    # Start with passages actually containing either cue, then change only the final token.
    a, b = net.ids[left], net.ids[right]
    pairs, controls = [], []
    for row in blocks.reshape(-1, 41):
        hits = np.flatnonzero(np.isin(row[15:], [a, b]))
        if len(hits):
            j = int(hits[0])
            pair = np.tile(row[j:j + 16], (2, 1))
            pair[:, -1] = [a, b]
            pairs.append(pair)
        else:
            controls.append(row[-16:])
    if min(len(pairs), len(controls)) < 8:
        raise ValueError('Too few observations')
    return np.array(pairs[:64]), np.array(controls[:64])


def run(net, books, left, right):
    raw = [samples(net, group, left, right) for group in (books[:4], books[4:6], books[6:])]
    seen = set()
    for pairs, controls in raw:
        prefixes = set(map(tuple, np.vstack([pairs[:, 0, :-1], controls[:, :-1]])))
        if seen.intersection(prefixes):
            raise ValueError('Shared prefix across partitions')
        seen.update(prefixes)
    train, valid, test = [capture(net, *rows) for rows in raw]
    w = net.w2[1]
    patch, _ = select(w, *train, *valid, strength=.15)
    result = dict(cues=[left, right], pairs=[len(x) for x, _ in raw],
                  controls=[len(x) for _, x in raw])
    if patch is not None:
        result['static'] = measure(w, patch.apply(w, .15), *test)
    try:
        flat = fit(w, *train, np.ones(len(train[0])))
        costs = probe(net, raw[0][0][:, 0], flat.write, .15)
        guided = fit(w, *train, costs)
    except ValueError as exc:
        return dict(result, rejected=str(exc))
    p, c = test
    a, b = p[:, 0].astype(float), p[:, 1].astype(float)
    y = (a - b).mean(0) @ w.T
    for name, model in [('uniform', flat), ('margin', guided)]:
        removed = (model(a) - model(b)).mean(0)
        result[name] = dict(remaining=np.linalg.norm(y-removed)/np.linalg.norm(y),
                            control=np.linalg.norm(model(c))/np.linalg.norm(c @ w.T),
                            reference=np.linalg.norm(model(b))/np.linalg.norm(b @ w.T),
                            coverage=np.mean(model.amount(a) > 0))
    return result


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        net = cls()
        books = data(f'{tag}-audit-tokens.npz')
        for left, right in [('.', ','), (' the', ' a'), (' of', ' to'), (' and', ' the')]:
            print(json.dumps(dict(tag=tag, **run(net, books, left, right)), allow_nan=False),
                  flush=True)
