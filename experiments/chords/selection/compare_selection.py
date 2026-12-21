"""Evaluate the gate with its previous decision, single signals and crossed delays."""
import json
import sys
from pathlib import Path
import numpy as np
from compare import load
from specificity import metrics
from trajectories import Tiny, Large, windows, trace, data
from lagged import sample
from benchmark_ablation import capture
from selective_chord import SelectiveChord

HERE = Path(__file__).resolve().parent
MODES = ('previous', 'height', 'support', 'product')


def panel(name, population, d):
    p, c, w = d['fit'], d['fit_ctrl'], d['w']
    n = len(d['test'])
    x = np.vstack((d['test'].reshape(-1, len(w[0])), d['test_ctrl']))
    y = x @ w.T
    edit = SelectiveChord.fit(p, c, w)
    answer = dict(panel=name, population=population, pairs=n, controls=len(x)-2*n)
    for mode in MODES:
        delta = edit.correction(x, mode=mode)
        rec = metrics(y, y-delta, n)
        norm = np.linalg.norm
        rec['reference'] = norm(delta[1:2*n:2])/norm(y[1:2*n:2])
        rec['active'] = int(np.count_nonzero(norm(delta, axis=1)))
        if rec['worst'] > .005+1e-10:
            raise ArithmeticError('Drift exceeded')
        answer[mode] = rec
    return answer


def check(name, group, d, reference=None):
    record = panel(name, group, d)
    if reference is not None:
        for key in ('control', 'paired', 'angular', 'excess'):
            np.testing.assert_allclose(record['previous'][key], reference[name][key],
                                       atol=1e-10, rtol=1e-9)
    print(json.dumps(record, allow_nan=False), flush=True)


def run(root):
    prior = {r['panel']:r['gated_kernel'] for r in
             map(json.loads, (HERE.parent/'equalized.jsonl').read_text().splitlines())}
    for name in list(prior)[:24]:
        check(name, 'refit', load(root/(name+'.npz')), prior)
    for tag, cls in [('s', Tiny), ('l', Large)]:
        net = cls()
        source = data(f'{tag}-audit-tokens.npz')
        p, c = trace(net, *windows(net, source[:4]))
        for suffix, lags in [('fresh8', (3, 5, 6, 7)), ('test', (8, 9, 10, 11))]:
            held = windows(net, data(f'cache/{tag}-{suffix}-tokens.npz')[6:], last=max(lags))
            a, b = trace(net, *held)
            for lag in lags:
                f = dict(w=net.w2[1].astype(float), fit=p[:, :, 0], fit_ctrl=c[:, 0],
                         test=a[:, :, lag-1], test_ctrl=b[:, lag-1])
                check(f'{tag}-{suffix}-{lag}', 'delay', f, prior)

        # Existing blocks repurposed as paired evaluation only after the rule was fixed.
        blocks = data(f'{tag}-completion.npz')
        if set(map(tuple, blocks.reshape(-1, 41))) & set(map(tuple, source.reshape(-1, 41))):
            raise ValueError('Overlapping source block')
        for lag in (1, 2, 4):
            f = load(root/f'audit-{tag}-{lag}.npz')
            np.testing.assert_array_equal(net.w2[1], f['w'])
            train, bg = sample(net, source[:4], lag)
            known = set(map(tuple, np.vstack((train.reshape(-1, 16), bg))))
            for i, group in enumerate(np.split(blocks, 2)):
                pairs, ctrl = sample(net, group, lag)
                if len(pairs) < 8 or len(ctrl) < 8:
                    raise ValueError('Insufficient held rows')
                keys = set(map(tuple, np.vstack((pairs.reshape(-1, 16), ctrl))))
                if keys & known:
                    raise ValueError('Repeated window')
                known.update(keys)
                test, other = capture(net, pairs, ctrl)
                f.update(test=test.astype(float), test_ctrl=other.astype(float))
                check(f'{tag}-reserve-{i}-{lag}', 'reserve', f)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
