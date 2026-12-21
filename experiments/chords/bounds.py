"""Per-row bounds and composition checks. No hyperparameters selected on test rows."""
import json
import sys
from pathlib import Path
import numpy as np
from chord import Chord
from compare import BUDGET, score, load, alternatives


def limit(x, move, w, budget):
    n = np.linalg.norm(move @ w.T, axis=1)
    allowed = budget*np.linalg.norm(x @ w.T, axis=1)
    return move * np.minimum(1., np.divide(allowed, n, out=np.zeros_like(n), where=n>0))[:, None]


def run(path):
    return compare(path.stem, load(path))


def compare(name, f):
    w, p, c = f['w'], f['fit'], f['fit_ctrl']
    m = Chord.fit(p, c)
    fixed = m.localize(direction=False)
    local = m.localize()
    # Fixed central ridge for the direct regression baseline. No validation tuning.
    direct = next(fn for k, a, fn in alternatives(p, c) if k == 'kernel' and a == .2)
    methods = dict(
        arc=lambda x, b: m.bounded(x, w, b),
        direction=lambda x, b: local.bounded(x, w, b),
        simple_clip=lambda x, b: x-limit(x, x-local.apply(x, 1.), w, b),
        fixed=lambda x, b: fixed.bounded(x, w, b),
        clipped=lambda x, b: x-limit(x, x-m.apply(x, 1.), w, b),
        kernel=lambda x, b: x-limit(x, direct(x), w, b))
    x = np.vstack((f['test'].reshape(-1, w.shape[1]), f['test_ctrl']))
    summary = dict(panel=name, rows=len(x))
    for name, fn in methods.items():
        info = score(w, f['test'], f['test_ctrl'], lambda x: x-fn(x, BUDGET))
        once = fn(x, BUDGET)
        first = .002
        second = (BUDGET-first)/(1+first)
        two = fn(fn(x, first), second)
        out = x @ w.T
        change = (x-once) @ w.T
        norm = np.linalg.norm
        ratio = norm(change, axis=1) / norm(out, axis=1)
        error = norm((two-once) @ w.T) / norm(change)
        if not np.isfinite(ratio).all() or max(ratio) > BUDGET+1e-10:
            raise ArithmeticError('Row drift exceeded')
        if name in ('arc', 'fixed', 'direction') and not error < 1e-9:
            raise ArithmeticError('Composition check failed')
        summary[name] = dict(**info, worst=float(max(ratio)), composition=error)
    return summary


if __name__ == '__main__':
    if sys.argv[2:] == ['--words']:
        for pair in ('and-the', 'of-to', 'the-a'):
            for tag in ('l', 's'):
                path = Path(sys.argv[1]) / f'{pair}-{tag}.npz'
                print(json.dumps(run(path), allow_nan=False), flush=True)
        sys.exit(0)
    for panel in ('audit', 'test', 'fresh8'):
        for tag in ('s', 'l'):
            for lag in (1, 2, 4):
                path = Path(sys.argv[1]) / f'{panel}-{tag}-{lag}.npz'
                print(json.dumps(run(path), allow_nan=False), flush=True)
