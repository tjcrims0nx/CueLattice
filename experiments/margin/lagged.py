"""Separate a causal trigger at t from a measured intervention at t + lag."""
from benchmark_ablation import Tiny, Large
from intervention import fit, intervene
from evaluate import data
from delay import delayed
from dataclasses import dataclass, replace
import json
import numpy as np


@dataclass(frozen=True)
class Lagged:
    gate: object
    lag: int

    def __call__(self, x):
        if x.ndim != 3 or self.lag < 1:
            raise ValueError('Need complete sequences and a positive lag')
        out = np.zeros((*x.shape[:-1], len(self.gate.write)), dtype=float)
        if x.shape[1] > self.lag:
            out[:, self.lag:] = self.gate(x[:, :-self.lag])
        return out


def sample(net, group, lag):
    if lag == 1:
        return delayed(net, group)
    a, b = net.ids['.'], net.ids[',']
    pairs, ctrl = [], []
    for block in group.reshape(-1, 41):
        hits = np.flatnonzero(np.isin(block[15-lag:-lag], (a, b)))
        if not len(hits):
            ctrl.append(block[-16:])
            continue
        j = int(hits[0])
        pair = np.tile(block[j:j+16], (2, 1))
        pair[:, -lag-1] = [a, b]
        pairs.append(pair)
    return np.array(pairs[:64]), np.array(ctrl[:64])


def run(tag, net, lag):
    books = data(f'{tag}-audit-tokens.npz')
    w = net.w2[1].astype(float)
    seen = set()

    def states(group):
        p, c = sample(net, group, lag)
        if np.any((p[:, 0] != p[:, 1]).sum(1) != 1):
            raise ValueError('Pairs must differ at one token')
        keys = set(map(tuple, np.vstack((p[:, 0, :-lag], c[:, :-lag]))))
        if seen & keys:
            raise ValueError('Overlapping trigger prefixes')
        seen.update(keys)
        contexts = np.vstack((p.reshape(-1, 16), c))
        traced = []

        def record(x):
            traced.append(x.copy())
            return np.zeros((*x.shape[:-1], len(w)), dtype=x.dtype)

        with intervene(net, record):
            for i in range(0, len(contexts), 32):
                batch = contexts[i:i+32]
                net.forward(np.column_stack((np.ones(len(batch), int), batch)))
        history = np.concatenate(traced)
        def split(index):
            vec = history[:, index]
            return vec[:2*len(p)].reshape(len(p), 2, -1), vec[2*len(p):]
        return split(-1-lag), split(-1), history

    early, late, _ = states(books[:4])
    early_test, late_test, history = states(books[6:])
    target = (late[0][:, 0].astype(float) - late[0][:, 1]).mean(0) @ w.T
    gate = fit(w, *early, np.ones(len(early[0])))
    method = Lagged(replace(gate, write=target), lag)
    after, other = late_test
    np.testing.assert_allclose(method(history)[:, -1], method.gate(history[:, -1-lag]), atol=1e-8)
    d = (after[:, 0].astype(float) - after[:, 1]).mean(0) @ w.T

    def assess(model, observations):
        p, c = observations
        shift = (model(p[:, 0]) - model(p[:, 1])).mean(0)
        return dict(reduction=1 - np.linalg.norm(d - shift)/np.linalg.norm(d),
                    coverage=np.mean(model.amount(p[:, 0]) > 0),
                    reference=np.linalg.norm(model(p[:, 1]))/np.linalg.norm(after[:, 1] @ w.T),
                    control=np.linalg.norm(model(c))/np.linalg.norm(other @ w.T))

    r = dict(tag=tag, lag=lag, pairs=len(after), controls=len(other),
             lagged=assess(method.gate, early_test))
    try:
        plain = fit(w, *late, np.ones(len(late[0])))
    except ValueError as exc:
        r['immediate'] = str(exc)
    else:
        r['immediate'] = assess(plain, late_test)
    return r


if __name__ == '__main__':
    for tag, cls in [('s', Tiny), ('l', Large)]:
        model = cls()
        for lag in (1, 2, 4):
            print(json.dumps(run(tag, model, lag), allow_nan=False), flush=True)
