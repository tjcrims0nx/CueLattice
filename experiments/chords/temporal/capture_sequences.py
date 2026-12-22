"""Cache unedited feed-forward inputs, including context before each paired change."""
from pathlib import Path
import sys
import numpy as np
from trajectories import windows, Tiny, Large, data


def capture(net, pairs, ctrl):
    stock = net.w2
    saved = []

    class Probe:
        __array_priority__ = 1000

        @property
        def T(self):
            return self

        def __rmatmul__(self, x):
            saved.append(x.copy())
            return x @ stock[1].T

    class Layers:
        def __getitem__(self, i):
            return Probe() if i == 1 else stock[i]

    z = np.vstack((pairs.reshape(-1, pairs.shape[-1]), ctrl))
    try:
        net.w2 = Layers()
        for start in range(0, len(z), 32):
            batch = z[start:start+32]
            net.forward(np.column_stack((np.ones(len(batch), dtype=int), batch)))
    finally:
        net.w2 = stock
    return np.concatenate(saved)


def build(net, tag, root):
    source = data(f'{tag}-audit-tokens.npz')
    known = set()
    for label, books, horizon in [
        ('fit', source[:4], 7), ('validation', source[4:6], 7),
        ('fresh8', data(f'cache/{tag}-fresh8-tokens.npz')[6:], 7),
        ('test', data(f'cache/{tag}-test-tokens.npz')[6:], 11)]:
        p, c = windows(net, books, horizon)
        keys = set(map(tuple, np.vstack((p[:, :, :16].reshape(-1, 16), c[:, :16]))))
        if known & keys:
            raise ValueError('Repeated prefix across splits')
        known.update(keys)
        if not np.all(p[:, 0, 14] == net.ids['.']) or not np.all(p[:, 1, 14] == net.ids[',']):
            raise ValueError('Wrong cue position')
        x = capture(net, p, c)
        if x.shape[:2] != (192, 16+horizon):
            raise ValueError('Unexpected model dimensions')
        np.save(root/f'{tag}-{label}.npy', x)
        print(tag, label, x.shape, flush=True)
    np.save(root/f'{tag}-w.npy', net.w2[1])


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    for tag, cls in [('s', Tiny), ('l', Large)]:
        build(cls(), tag, dest)
