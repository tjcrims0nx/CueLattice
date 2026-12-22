"""Recreate paired interventions and cache only activation rows for analysis."""
from benchmark_ablation import Tiny, Large, ROOT, capture
from lagged import sample
from evaluate import data
import numpy as np
from pathlib import Path
import sys


def panels(net, tag, directory, panel):
    books = data(f'{tag}-audit-tokens.npz' if panel == 'audit' else f'cache/{tag}-{panel}-tokens.npz')
    for lag in (1, 2, 4):
        arrays = {'w': net.w2[1].copy()}
        seen = set()
        for name, group in zip(('fit', 'validation', 'test'), (books[:4], books[4:6], books[6:])):
            p, c = sample(net, group, lag)
            if not (np.all(p[:, 0, -lag-1] == net.ids['.']) and
                    np.all(p[:, 1, -lag-1] == net.ids[',']) and
                    np.all((p[:, 0] != p[:, 1]).sum(1) == 1) and
                    np.all(c[:, -lag-1] != net.ids['.'])):
                raise ValueError('Unexpected cue or context')
            keys = set(map(tuple, np.vstack((p.reshape(-1, 16), c))))
            if seen & keys:
                raise ValueError('Repeated window across splits')
            seen.update(keys)
            a, b = capture(net, p, c)
            arrays[name] = a
            arrays[name + '_ctrl'] = b
        dest = directory / f'{panel}-{tag}-{lag}.npz'
        np.savez(dest, **arrays)
        print(dest, flush=True)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    for panel in sys.argv[2:] or ['audit', 'test', 'fresh8']:
        for tag, cls in [('s', Tiny), ('l', Large)]:
            panels(cls(), tag, dest, panel)
