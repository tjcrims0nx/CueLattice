"""Factorial comparison of localizing the reference vs the direction."""
import json
from pathlib import Path
import sys
from chord import Chord
from compare import load, score, BUDGET


def run(path):
    f = load(path)
    fit = Chord.fit(f['fit'], f['fit_ctrl'])
    record = dict(panel=path.stem)
    for a, b, name in [(0, 0, 'fixed'), (1, 0, 'reference'), (0, 1, 'direction'), (1, 1, 'both')]:
        model = fit.localize(reference=bool(a), direction=bool(b))
        record[name] = score(f['w'], f['test'], f['test_ctrl'],
                             lambda x: x-model.bounded(x, f['w'], BUDGET))
    return record


if __name__ == '__main__':
    root = Path(sys.argv[1])
    names = [f'{p}-{t}-{n}' for p in ('audit', 'test', 'fresh8')
             for t in ('s', 'l') for n in (1, 2, 4)]
    names.extend(f'{p}-{t}' for p in ('and-the', 'of-to', 'the-a') for t in ('l', 's'))
    for panel in names:
        print(json.dumps(run(root / (panel + '.npz')), allow_nan=False), flush=True)
