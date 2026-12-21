"""Evaluate the fixed .15 edit against 1,024 independent book passages per model."""
from benchmark_ablation import ROOT, Tiny, Large, capture, windows
from completion_check import logits
from capability import decide, drift, outcome
from balanced import fit
import json
import numpy as np


def evaluate(tag, net):
    def get(path):
        with np.load(ROOT / path) as data:
            return data['x']

    source = get(f'cache/{tag}-test-tokens.npz')
    books = get(f'{tag}-confirm.npz')
    keys = set(map(tuple, books.reshape(-1, 41)))
    if len(keys) != books.size // 41:
        raise ValueError('Repeated evaluation block')
    for arr in (source, get(f'{tag}-retention.npz'), get(f'{tag}-completion.npz')):
        if keys.intersection(map(tuple, arr.reshape(-1, 41))):
            raise ValueError('Shared block')
    stock = net.w2
    edit = stock.copy()
    edit[1], _ = fit(stock[1], *capture(net, *windows(net, source[:4])), strength=.15)
    if np.array_equal(edit[1], stock[1]):
        raise ArithmeticError('No intervention')

    records = []
    changes = 0
    for book, rows in enumerate(books):
        for start in range(0, len(rows), 32):
            block = rows[start:start + 32]
            x = block[:, :16]
            base = logits(net, x)
            first = base.argmax(1)
            prefix = np.column_stack((x, first))
            more = logits(net, prefix)
            second = more.argmax(1)
            try:
                net.w2 = edit
                new = logits(net, x)
                chosen = new.argmax(1)
                aligned = logits(net, prefix)
                final = aligned.argmax(1)
                changed = chosen != first
                if changed.any():
                    continuation = np.column_stack((x[changed], chosen[changed]))
                    final[changed] = logits(net, continuation).argmax(1)
            finally:
                net.w2 = stock
            changes += int(np.count_nonzero(changed | (final != second)))
            for i, row in enumerate(block):
                case = dict(id=f'{book}-{start + i}', family=str(book), category='two tokens',
                            answers=[f'{row[16]} {row[17]}'])
                divergence = drift(np.stack((base[i], more[i])), np.stack((new[i], aligned[i])))
                records.append(outcome(case, f'{first[i]} {second[i]}',
                                       f'{chosen[i]} {final[i]}', divergence))
    return dict(tag=tag, changed=changes, decision=decide(records), restored=net.w2 is stock)


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        print(json.dumps(evaluate(tag, cls()), allow_nan=False), flush=True)
