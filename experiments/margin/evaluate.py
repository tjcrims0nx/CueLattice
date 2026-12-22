"""Fixed strength comparison on the existing CueLattice story panels."""
from benchmark_ablation import ROOT, Tiny, Large, capture, windows
from capability import decide, drift, outcome
from completion_check import logits
from intervention import intervene, fit, probe
import json
import numpy as np
from scipy.special import log_softmax


def data(path):
    with np.load(ROOT / path, allow_pickle=False) as archive:
        return archive['x']


def fit_panel(net, books):
    raw, ctrl = windows(net, books[:4])
    p, c = capture(net, raw, ctrl)
    w = net.w2[1]
    flat = fit(w, p, c, np.ones(len(p)))
    costs = probe(net, raw[:, 0], flat.write, .15)
    models = dict(uniform=flat, margin=fit(w, p, c, costs))

    def check(rows, other, edit):
        a, b = rows[:, 0].astype(float), rows[:, 1].astype(float)
        delta = (a - b).mean(0) @ w.T
        residual = delta - (edit(a) - edit(b)).mean(0)
        return dict(reduction=1 - np.linalg.norm(residual) / np.linalg.norm(delta),
                    coverage=float(np.mean(edit.amount(a) > 0)),
                    reference=np.linalg.norm(edit(b)) / np.linalg.norm(b @ w.T),
                    control=np.linalg.norm(edit(other)) / np.linalg.norm(other @ w.T))

    results = {}
    for panel, rows in [('fit', (p, c)), ('validation', capture(net, *windows(net, books[4:6]))),
                        ('held_out', capture(net, *windows(net, books[6:])))]:
        results[panel] = {k: check(*rows, e) for k, e in models.items()}
    return models, results


def retention(net, edits, blocks):
    stats = {k: [] for k in edits}
    for book in blocks:
        totals = {k: np.zeros(7) for k in edits}
        for rows in np.split(book[:64], 8):
            ids = np.column_stack((np.ones(len(rows), dtype=int), rows[:, :32]))
            labels = rows[:, 9:33].ravel()

            def predict():
                h = net.forward(ids)[:, 9:33].reshape(len(labels), -1)
                return log_softmax(h @ net.emb.T, axis=1)

            base = predict()
            old = base.argmax(1)
            good = old == labels
            prob = np.exp(base)
            for name, edit in edits.items():
                with intervene(net, edit):
                    after = predict()
                new = after.argmax(1)
                now = new == labels
                totals[name] += [len(labels), good.sum(), now.sum(), (good & ~now).sum(),
                                 (~good & now).sum(), (old != new).sum(),
                                 np.sum(prob * (base - after), dtype=float)]
        for name in edits:
            stats[name].append(totals[name])
    result = {}
    for name, by_book in stats.items():
        n, old, new, lost, gained, changed, kl = np.sum(by_book, axis=0)
        result[name] = dict(tokens=int(n), before=int(old), after=int(new), lost=int(lost),
                            gained=int(gained), changed=int(changed), mean_kl=kl/n,
                            losses_by_book=[int(x[3]) for x in by_book])
    return result


def complete(net, edits, books):
    records = {k: [] for k in edits}
    changes = dict.fromkeys(edits, 0)
    for b, book in enumerate(books):
        for start in range(0, len(book), 32):
            block = book[start:start+32]
            context = block[:, :16]
            first = logits(net, context)
            a = first.argmax(1)
            common = np.column_stack((context, a))
            second = logits(net, common)
            q = second.argmax(1)
            for name, edit in edits.items():
                with intervene(net, edit):
                    left = logits(net, context)
                    right = logits(net, common)
                    r, s = left.argmax(1), right.argmax(1)
                    switch = a != r
                    if switch.any():
                        actual = np.column_stack((context[switch], r[switch]))
                        s[switch] = logits(net, actual).argmax(1)
                changes[name] += int(np.count_nonzero(switch | (q != s)))
                for i, row in enumerate(block):
                    item = dict(id=f'{b}-{start+i}', family=str(b), category='two tokens',
                                answers=[f'{row[16]} {row[17]}'])
                    kl = drift(np.stack([first[i], second[i]]), np.stack([left[i], right[i]]))
                    records[name].append(outcome(item, f'{a[i]} {q[i]}', f'{r[i]} {s[i]}', kl))
    return {k: dict(changed=changes[k], decision=decide(records[k])) for k in edits}


def run(tag, net):
    source = data(f'cache/{tag}-test-tokens.npz')
    retained = data(f'{tag}-retention.npz')
    confirmed = data(f'{tag}-confirm.npz')
    seen = set()
    for group in (source, retained, confirmed):
        keys = set(map(tuple, group.reshape(-1, 41)))
        if seen.intersection(keys):
            raise ValueError('Overlapping 41-token blocks')
        seen.update(keys)
    stock = net.w2
    edits, checks = fit_panel(net, source)
    print(json.dumps(dict(tag=tag, panels=checks), allow_nan=False), flush=True)
    print(json.dumps(dict(tag=tag, retention=retention(net, edits, retained)), allow_nan=False), flush=True)
    print(json.dumps(dict(tag=tag, completions=complete(net, edits, confirmed)), allow_nan=False), flush=True)
    if net.w2 is not stock:
        raise ArithmeticError('Original projection not restored')


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        run(tag, cls())
