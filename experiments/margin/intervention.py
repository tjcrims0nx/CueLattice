"""Local activation experiment for the two NumPy story models."""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_softmax


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@contextmanager
def intervene(net, correction):
    """Temporarily intercept the second feed-forward output, at every position."""
    original = net.w2

    class Matrix:
        __array_priority__ = 1000

        @property
        def T(self):
            return self

        def __rmatmul__(self, x):
            out = x @ original[1].T
            return out - correction(x).astype(out.dtype)

    class Layers:
        def __getitem__(self, layer):
            return Matrix() if layer == 1 else original[layer]

    try:
        net.w2 = Layers()
        yield
    finally:
        net.w2 = original


def probe(net, contexts, write, strength):
    """Cost of a uniform intervention confined to the last calibration position."""
    ids = np.column_stack((np.ones(len(contexts), dtype=int), contexts))

    def perturb(x):
        correction = np.zeros((*x.shape[:-1], len(write)), dtype=x.dtype)
        correction[:, -1] = strength * write
        return correction

    def last():
        chunks = [net.forward(ids[i:i + 16])[:, -1] for i in range(0, len(ids), 16)]
        return log_softmax((np.vstack(chunks) @ net.emb.T).astype(float), axis=1)

    base = last()
    with intervene(net, perturb):
        tilted = last()
    return risk(base, tilted)


def risk(base, tilted):
    """Observe the loss of the incumbent winner's lead, including new challengers."""
    if (base.shape != tilted.shape or base.ndim != 2 or base.shape[1] < 2
            or not np.isfinite(base).all() or not np.isfinite(tilted).all()):
        raise ValueError('Invalid probe distributions')
    row = np.arange(len(base))
    winner = base.argmax(1)

    def lead(values):
        others = values.copy()
        others[row, winner] = -np.inf
        return values[row, winner] - others.max(1)

    before = lead(base)
    damage = np.maximum(before - lead(tilted), 0) / (before + .05)
    kl = np.maximum((np.exp(base) * (base - tilted)).sum(1), 0.)
    return 1 + np.minimum(8., 4 * damage + kl / max(np.median(kl), 1.e-8))


@dataclass(frozen=True)
class Intervention:
    axis: np.ndarray
    edge: float
    width: float
    keys: np.ndarray
    costs: np.ndarray
    write: np.ndarray
    scale: float
    cap: float

    def amount(self, x):
        shape = x.shape[:-1]
        rows = np.asarray(x, dtype=float).reshape(-1, len(self.axis))
        gate = np.clip((rows @ self.axis - self.edge) / self.width, 0., 1.)
        active = gate > 0
        if active.any():
            scores = _unit(rows[active]) @ self.keys.T
            k = min(8, len(self.keys))
            idx = np.argpartition(scores, -k, axis=1)[:, -k:]
            gate[active] /= self.costs[idx].mean(1)
        return np.minimum(self.scale * gate, self.cap).reshape(shape)

    def __call__(self, x):
        return self.amount(x)[..., None] * self.write


def fit(weight, pairs, controls, costs, strength=.15):
    """Match a mean contrast budget and exclude every calibration reference."""
    w, p, c, costs = [np.asarray(v, dtype=float) for v in (weight, pairs, controls, costs)]
    if (w.ndim != 2 or p.ndim != 3 or p.shape[1:] != (2, w.shape[1])
            or c.ndim != 2 or c.shape[1] != w.shape[1] or len(c) < 2 or len(p) < 8
            or costs.shape != (len(p),) or np.any(costs < 1) or not 0 < strength <= .5
            or not all(np.isfinite(v).all() for v in (p, c, w, costs))):
        raise ValueError('Invalid training observations')
    target, ref = p[:, 0], p[:, 1]
    delta = (target - ref).mean(0)
    write = w @ delta
    if np.linalg.norm(write) < 1e-10:
        raise ValueError('Missing contrast')
    bg = np.vstack((ref, c))
    scatter = bg.T @ bg
    scatter.flat[::len(delta) + 1] += np.mean(bg**2) * len(bg) * .5 + 1e-12
    axis = np.linalg.solve(scatter, delta)
    axis /= axis @ delta
    edge = (bg @ axis).max() + 1e-8
    width = np.median(target @ axis) - edge
    if width <= 1e-8:
        raise ValueError('Insufficient separation from protected inputs')
    # A bounded per-position gain prevents a handful of outliers absorbing the edit.
    obj = Intervention(axis, edge, width, _unit(target), costs, write, 1., 2 * strength)
    raw = Intervention(axis, edge, width, obj.keys, costs, write, 1., 1.).amount(target)

    def error(scale):
        return np.minimum(scale * raw, obj.cap).mean() - strength

    if error(1e5) < 0:
        raise ValueError('Infeasible budget')
    scale = brentq(error, 0., 1.e5)
    return Intervention(axis, edge, width, obj.keys, costs, write, scale, obj.cap)
