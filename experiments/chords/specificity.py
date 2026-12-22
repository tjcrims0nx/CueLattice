"""Challenge paired reductions with global scaling, angular and mismatched controls."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from chord import Chord
from compare import load, BUDGET, alternatives
from bounds import limit


class Radial(Chord):
    """Move along the entire residual from the predicted reference within the span."""

    def coordinates(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.span) or not np.isfinite(x).all():
            raise ValueError('Invalid rows')
        proj = x @ self.span
        key = x - proj @ self.span.T
        gram = np.exp(-cdist(key, self.residuals, 'sqeuclidean') / self.scale)
        base = np.split(self.center + self.mix * (gram @ self.coefficients), 2, axis=1)[0]
        delta = proj-base
        length = np.linalg.norm(delta, axis=1)
        unit = np.divide(delta, length[:, None], out=np.zeros_like(delta),
                         where=length[:, None] > 0)
        return length, unit @ self.span.T


def metrics(before, after, count):
    norm = np.linalg.norm
    def normalized(x):
        return x / norm(x, axis=1, keepdims=True)

    def effect(a, b, shift):
        def difference(x):
            y, z = x[:2*count].reshape(count, 2, -1).transpose(1, 0, 2)
            return y - np.roll(z, shift, axis=0)
        return 1 - norm(difference(b)) / norm(difference(a))

    x, y = normalized(before), normalized(after)
    angular = effect(x, y, 0)
    mismatched = np.mean([effect(x, y, k) for k in (1, 7, 19)])
    drift = norm(before-after, axis=1)/norm(before, axis=1)
    control = slice(2*count, None)
    return dict(paired=effect(before, after, 0), angular=angular, mismatched=mismatched,
                excess=angular-mismatched, worst=drift.max(),
                control=norm((before-after)[control])/norm(before[control]))


def audit(name, f):
    p, c, w = f['fit'], f['fit_ctrl'], f['w']
    n = len(f['test'])
    x = np.vstack((f['test'].reshape(-1, w.shape[1]), f['test_ctrl']))
    out = x @ w.T
    wrong = p.copy()
    wrong[:, 1] = np.roll(wrong[:, 1], 1, axis=0)
    direct = next(fn for k, a, fn in alternatives(p, c) if k == 'kernel' and a == .2)
    result = dict(panel=name, scale=metrics(out, (1-BUDGET)*out, n),
                  kernel=metrics(out, (x-limit(x, direct(x), w, BUDGET)) @ w.T, n))
    for kind, model in [('direction', Chord.fit(p, c).localize()),
                        ('wrong_direction', Chord.fit(wrong, c).localize()),
                        ('radial', Radial.fit(p, c)), ('constant', Radial.fit(p, c, mix=0.)),
                        ('wrong', Radial.fit(wrong, c))]:
        once = model.bounded(x, w, BUDGET)
        first = model.bounded(x, w, .002)
        twice = model.bounded(first, w, (BUDGET-.002)/1.002)
        record = metrics(out, once @ w.T, n)
        record['composition'] = np.linalg.norm((once-twice)@w.T)/np.linalg.norm((x-once)@w.T)
        if not (record['worst'] <= BUDGET+1e-10 and record['composition'] < 1e-9):
            raise ArithmeticError(kind)
        result[kind] = record
    return result


if __name__ == '__main__':
    root = Path(sys.argv[1])
    panels = [f'{p}-{tag}-{lag}' for p in ('audit', 'test', 'fresh8')
              for tag in ('s', 'l') for lag in (1, 2, 4)]
    panels += [f'{pair}-{tag}' for pair in ('and-the', 'of-to', 'the-a') for tag in ('l', 's')]
    for name in panels:
        print(json.dumps(audit(name, load(root / (name+'.npz'))), allow_nan=False), flush=True)
