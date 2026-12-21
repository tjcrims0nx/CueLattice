"""Check composition on the selected interventions and test shuffled pairing."""
from pathlib import Path
import json
import sys
import numpy as np
from compare import select, load, score
from chord import Chord


def verify(path):
    f = load(path)
    w, p, c = f['w'], f['fit'], f['fit_ctrl']
    v, vc = f['validation'], f['validation_ctrl']
    held, hc = f['test'], f['test_ctrl']
    x = np.vstack((held.reshape(-1, w.shape[1]), hc))
    norm = np.linalg.norm
    choices = select(w, p, c, v, vc)
    _, offset, strength, calibrated = choices['chord']
    model = Chord.fit(p, c)
    once = model.apply(x, strength, offset)
    np.testing.assert_allclose(x - calibrated(x), once, atol=1e-12)
    full = model.apply(x, 1., offset)
    size = norm(x-full)
    if size < 1e-12:
        raise ArithmeticError('Vacant intervention')
    twice = model.apply(once, strength, offset)
    combined = model.apply(x, strength*(2-strength), offset)
    invariant = lambda rows: rows-(rows @ model.span) @ model.span.T
    height, direction = model.coordinates(once)
    undo = once + strength/(1-strength) * np.maximum(height-offset, 0.)[:, None]*direction
    tests = dict(context=norm(invariant(once)-invariant(x))/size,
                 composition=norm(twice-combined)/size,
                 idempotence=norm(model.apply(full, 1., offset)-full)/size,
                 inverse=norm(undo-x)/size)
    if max(tests.values()) > 1e-9:
        raise ArithmeticError(tests)
    # Preserve both training marginals, break correspondence. Refit with the same search.
    shuffled = []
    for shift in (1, 7, 19):
        perm = p.copy()
        perm[:, 1] = np.roll(p[:, 1], shift, axis=0)
        alternative = select(w, perm, c, v, vc)['chord'][-1]
        shuffled.append(score(w, held, hc, alternative))
    return dict(panel=path.stem, rows=len(x), errors=tests,
                paired=score(w, held, hc, calibrated)['paired'],
                shifted_pairs=shuffled)


if __name__ == '__main__':
    for panel in ('audit', 'test', 'fresh8'):
        for tag in ('s', 'l'):
            for lag in (1, 2, 4):
                path = Path(sys.argv[1]) / f'{panel}-{tag}-{lag}.npz'
                print(json.dumps(verify(path), allow_nan=False), flush=True)
