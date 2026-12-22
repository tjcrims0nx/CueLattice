"""Conditional chord ablation with paired and background evidence."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist
from chord import Chord


@dataclass(frozen=True)
class SelectiveChord:
    chord: Chord
    weight: np.ndarray
    anchors: np.ndarray
    width: float
    evidence: np.ndarray
    change: np.ndarray

    @classmethod
    def fit(cls, pairs, controls, weight):
        model = Chord.fit(pairs, controls)
        w = np.array(weight, dtype=float, copy=True)
        if np.iscomplexobj(weight) or w.ndim != 2 or w.shape[1] != len(model.span) or not len(w) or not np.isfinite(w).all():
            raise ValueError('Expected a finite output projection')
        a, b = np.asarray(pairs, dtype=float).transpose(1, 0, 2)
        x = np.vstack((a, b, np.asarray(controls, dtype=float)))
        dist = cdist(x, x, 'sqeuclidean')
        width = float(np.median(dist[np.triu_indices(len(x), 1)]))
        if not np.isfinite(width) or width <= 0:
            raise ValueError('Degenerate anchor geometry')
        gram = np.exp(-dist / width)
        labels = np.zeros(len(x))
        labels[:len(a)] = 1.
        evidence = np.linalg.solve(gram + .01*np.eye(len(x)), labels)
        # Kernel regression commutes with W. Store only projected displacements.
        target = np.zeros((len(x), len(w)))
        target[:len(a)] = (a-b) @ w.T
        change = np.linalg.solve(gram + .2*np.eye(len(x)), target)
        return cls(model, w, x, width, evidence, change)

    def signals(self, rows):
        if np.iscomplexobj(rows):
            raise ValueError('Real activation rows required')
        x = np.asarray(rows, dtype=float)
        height, _ = self.chord.coordinates(x)
        similarity = np.exp(-cdist(x, self.anchors, 'sqeuclidean') / self.width)
        score = similarity @ self.evidence
        return np.clip(height, 0., 1.), score, similarity

    def correction(self, rows, budget=.005, *, mode='product'):
        """Return the output to subtract from a bias-free projection at each position."""
        if not np.isfinite(budget) or not 0 <= budget <= 1:
            raise ValueError('Invalid budget')
        raw = np.asarray(rows)
        if raw.ndim < 2 or raw.shape[-1] != len(self.chord.span):
            raise ValueError('Wrong activation shape')
        x = raw.reshape(-1, raw.shape[-1])
        h, support, k = self.signals(x)
        if mode == 'product':
            active = h*support > .30
        elif mode == 'height':
            active = h > .30
        elif mode == 'support':
            active = support > .30
        elif mode == 'previous':
            active = self.chord.localize().coordinates(x)[0] > 0.
        else:
            raise ValueError('Unknown selection mode')
        out = np.zeros((len(x), len(self.weight)))
        if budget and active.any():
            move = k[active] @ self.change
            norm = np.linalg.norm(move, axis=1)
            cap = budget*np.linalg.norm(x[active].astype(float) @ self.weight.T, axis=1)
            scale = np.divide(cap, norm, out=np.zeros_like(norm), where=norm>0)
            out[active] = move * np.minimum(1., scale)[:, None]
        if not np.isfinite(out).all():
            raise ArithmeticError('Invalid displacement')
        return out.reshape(*raw.shape[:-1], len(self.weight))
