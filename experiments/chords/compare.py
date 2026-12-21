"""Matched validation budget, with all test rows excluded from model selection."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.distance import cdist
from chord import Chord

BUDGET = .005


def score(w, pairs, ctrl, movement):
    a, b = pairs[:, 0], pairs[:, 1]
    d = (a-b) @ w.T
    ca, cb, cc = (movement(x) @ w.T for x in (a, b, ctrl))
    residual = d-(ca-cb)
    norm = np.linalg.norm
    return dict(paired=1-norm(residual)/norm(d),
                mean=1-norm(residual.mean(0))/norm(d.mean(0)),
                reference=norm(cb)/norm(b @ w.T), control=norm(cc)/norm(ctrl @ w.T))


def alternatives(p, c):
    a, b = p[:, 0], p[:, 1]
    for mix, name in [(1., 'chord'), (0., 'fixed')]:
        model = Chord.fit(p, c, mix=mix)
        for offset in (0., .25, .5):
            def correction(x, m=model, h=offset):
                return x-m.apply(x, 1., h)
            yield name, offset, correction
    x = np.vstack((a, b, c))
    y = np.vstack((a-b, np.zeros_like(b), np.zeros_like(c)))
    squared = cdist(x, x, 'sqeuclidean')
    width = np.median(squared[np.triu_indices(len(x), 1)])
    for name in ('linear', 'kernel'):
        def similarity(t, kind=name):
            if kind == 'linear':
                return (t @ x.T) / (np.linalg.norm(x)**2/len(x))
            return np.exp(-cdist(t, x, 'sqeuclidean')/width)
        gram = similarity(x)
        for ridge in (.01, .2, 1.):
            coeff = np.linalg.solve(gram + ridge*np.eye(len(x)), y)
            yield name, ridge, lambda t, weights=coeff, sim=similarity: sim(t) @ weights


def select(w, fit, c, validation, other):
    choices = {}
    for name, knob, move in alternatives(fit, c):
        full = score(w, validation, other, move)
        rate = min(1., BUDGET / max(full['reference'], full['control'], 1e-12))
        def calibrated(x, f=move, strength=rate):
            return strength * f(x)
        metric = score(w, validation, other, calibrated)
        if metric['paired'] > choices.get(name, (-np.inf,))[0]:
            choices[name] = metric['paired'], knob, rate, calibrated
    return choices


def load(path):
    with np.load(path, allow_pickle=False) as src:
        return {key: src[key].astype(float) for key in src.files}


def run(path):
    f = load(path)
    w, p, c = f['w'], f['fit'], f['fit_ctrl']
    choices = select(w, p, c, f['validation'], f['validation_ctrl'])
    result = dict(panel=path.stem)
    for name, (valid, knob, rate, move) in choices.items():
        observed = score(w, f['test'], f['test_ctrl'], move)
        result[name] = dict(validation_paired=valid, parameter=knob, strength=rate,
                            within_budget=bool(max(observed['control'], observed['reference']) <= BUDGET),
                            **observed)
    # The prior task makes the punctuation label available. Test a rule using it directly.
    # Each target contains a period at the known lag, references and controls do not.
    train = (p[:, 0]-p[:, 1]).mean(0) @ w.T
    test = (f['test'][:, 0]-f['test'][:, 1]) @ w.T
    norm = np.linalg.norm
    result['token_rule'] = dict(mean=1-norm(test.mean(0)-.15*train)/norm(test.mean(0)),
                                paired=1-norm(test-.15*train)/norm(test))
    model = Chord.fit(p, c)
    x = np.vstack((f['test'][:, 0], f['test'][:, 1], f['test_ctrl']))
    full = model.apply(x, 1.)
    result['idempotence'] = norm(model.apply(full, 1.)-full)/max(norm(x-full), 1e-12)
    composed = model.apply(model.apply(x, .4), .65)
    result['composition'] = norm(composed-model.apply(x, .79))/max(norm(x-full), 1e-12)
    return result


if __name__ == '__main__':
    for panel in ('audit','test','fresh8'):
        for tag in ('s','l'):
            for lag in (1,2,4):
                file = Path(sys.argv[1]) / f'{panel}-{tag}-{lag}.npz'
                print(json.dumps(run(file), allow_nan=False), flush=True)
