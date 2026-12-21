"""Run the bounded rule on all positions, then check real next-token retention."""
import json
from pathlib import Path
import numpy as np
from benchmark_ablation import Tiny, Large
from evaluate import data, complete, retention
from compare import load, BUDGET
from chord import Chord


def run(tag, net, root, mode="both"):
    f = load(root / f'audit-{tag}-1.npz')
    w = f['w']
    np.testing.assert_array_equal(w, net.w2[1])
    if mode == 'radial':
        from specificity import Radial
        model = Radial.fit(f['fit'], f['fit_ctrl'])
    else:
        model = Chord.fit(f['fit'], f['fit_ctrl'])
    if mode == 'direction':
        model = model.localize()
    stock = net.w2
    for name, fn, sample in [('retention', retention, 'retention'), ('completion', complete, 'confirm')]:
        block = data(f'{tag}-{sample}.npz')
        if set(map(tuple, block.reshape(-1, 41))) & set(map(tuple, data(f'{tag}-audit-tokens.npz').reshape(-1,41))):
            raise ValueError('Overlapping source block')
        worst = 0.
        rows = 0

        def correction(x):
            nonlocal worst, rows
            z = x.reshape(-1, x.shape[-1]).astype(float)
            diff = (z-model.bounded(z, w, BUDGET)) @ w.T
            ratio = np.linalg.norm(diff, axis=1) / np.maximum(np.linalg.norm(z@w.T, axis=1), 1e-30)
            worst = max(worst, float(ratio.max()))
            rows += len(z)
            if not np.isfinite(ratio).all() or worst > BUDGET + 1e-10:
                raise ArithmeticError('Correction over budget')
            return diff.reshape(*x.shape[:-1], len(w))

        result = fn(net, {'arc':correction}, block)
        if net.w2 is not stock:
            raise RuntimeError('Failed to restore weights')
        record = {'tag':tag, name:result['arc'], 'rows':rows, 'worst':worst}
        if mode != 'both':
            record['variant'] = mode
        print(json.dumps(record,
                         allow_nan=False), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--direction', dest='mode', action='store_const', const='direction')
    group.add_argument('--radial', dest='mode', action='store_const', const='radial')
    parser.set_defaults(mode='both')
    args = parser.parse_args()
    for tag, cls in [('s', Tiny), ('l', Large)]:
        run(tag, cls(), args.root, args.mode)
