"""Post-selection replication of the lag-one contrast on the eight confirmation books."""
from pathlib import Path
import sys
import numpy as np
from benchmark_ablation import Tiny, Large, capture
from lagged import sample
from evaluate import data
from compare import load
from compare_selection import check


def windows(p, c):
    return set(map(tuple, np.vstack((p.reshape(-1, 16), c))))


def run(root, tag, net):
    f = load(root / f'audit-{tag}-1.npz')
    np.testing.assert_array_equal(net.w2[1], f['w'])
    seen = set()
    for suffix in ('audit-tokens', 'completion'):
        blocks = data(f'{tag}-{suffix}.npz')
        for group in np.split(blocks, 2):
            seen.update(windows(*sample(net, group, 1)))
    for index, group in enumerate(data(f'{tag}-confirm.npz')):
        p, c = sample(net, group, 1)
        keys = windows(p, c)
        if keys & seen or len(p) != 64 or len(c) == 0:
            raise ValueError('Non-independent or empty panel')
        seen.update(keys)
        pairs, ctrl = capture(net, p, c)
        f.update(test=pairs.astype(float), test_ctrl=ctrl.astype(float))
        check(f'{tag}-confirm-{index+1}', 'by_book', f)


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        run(Path(sys.argv[1]), tag, cls())
