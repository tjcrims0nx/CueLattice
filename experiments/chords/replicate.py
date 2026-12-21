"""Refit the frozen comparison on three other token contrasts at one-step delay."""
from benchmark_ablation import Tiny, Large, capture
from evaluate import data
from compare import run
from pathlib import Path
import json
import numpy as np
import sys


def sample(group, left, right):
    pairs, controls = [], []
    for row in group.reshape(-1, 41):
        hit = np.flatnonzero(np.isin(row[14:-1], [left, right]))
        if len(hit):
            start = int(hit[0])
            pair = np.tile(row[start:start+16], (2, 1))
            pair[:, -2] = (left, right)
            pairs.append(pair)
        else:
            controls.append(row[-16:])
    if min(len(pairs), len(controls)) < 8:
        raise ValueError('Insufficient observations')
    return np.array(pairs[:64]), np.array(controls[:64])


def replicate(tag, net, root, left, right):
    books = data(f'{tag}-audit-tokens.npz')
    arrays = {'w': net.w2[1].copy()}
    seen = set()
    counts = []
    for name, group in zip(('fit', 'validation', 'test'), (books[:4], books[4:6], books[6:])):
        p, c = sample(group, net.ids[left], net.ids[right])
        counts.append([len(p), len(c)])
        keys = set(map(tuple, np.vstack((p.reshape(-1, 16), c))))
        if seen & keys:
            raise ValueError('Repeated window across splits')
        seen.update(keys)
        arrays[name], arrays[name+'_ctrl'] = capture(net, p, c)
    path = root / f'{left.strip()}-{right.strip()}-{tag}.npz'
    np.savez(path, **arrays)
    record = run(path)
    record['counts'] = counts
    return record


if __name__ == '__main__':
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True, parents=True)
    for tag, cls in [('s', Tiny), ('l', Large)]:
        net = cls()
        for left, right in [(' the', ' a'), (' of', ' to'), (' and', ' the')]:
            print(json.dumps(replicate(tag, net, root, left, right), allow_nan=False), flush=True)
