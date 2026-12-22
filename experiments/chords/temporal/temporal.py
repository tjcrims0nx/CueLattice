"""Causal CueLattice ablation with a finite budget after each confirmed decision."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist
from selective_chord import SelectiveChord


def unit(x):
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, lengths, out=np.zeros_like(x), where=lengths>0)


@dataclass(frozen=True)
class Predictor:
    points: np.ndarray
    width: float
    coefficients: np.ndarray

    @classmethod
    def fit(cls, x, target, ridge):
        dist = cdist(x, x, 'sqeuclidean')
        width = float(np.median(dist[np.triu_indices(len(x), 1)]))
        if not np.isfinite(width) or width <= 0:
            raise ValueError('Insufficient variation')
        gram = np.exp(-dist/width)
        return cls(x.copy(), width, np.linalg.solve(gram+ridge*np.eye(len(x)), target))

    def __call__(self, x):
        return np.exp(-cdist(x, self.points, 'sqeuclidean')/self.width) @ self.coefficients


@dataclass(frozen=True)
class TemporalChord:
    first: SelectiveChord
    prior: Predictor
    later: Predictor
    horizon: int = 10

    @classmethod
    def fit(cls, pairs, controls, weight):
        """Calibration begins at the cue. Use only offsets 0, 1, 2, 4 and 7."""
        if any(np.iscomplexobj(x) for x in (pairs, controls, weight)):
            raise ValueError('Real values required')
        p, c, w = [np.asarray(x, dtype=float) for x in (pairs, controls, weight)]
        if (p.ndim != 4 or p.shape[1] != 2 or p.shape[2] < 8 or c.ndim != 3
                or c.shape[1:] != p.shape[2:] or not np.isfinite(p).all() or not np.isfinite(c).all()):
            raise ValueError('Expected pairs [n,2,time,width] and controls [m,time,width]')
        first = SelectiveChord.fit(p[:, :, 1], c[:, 1], w)
        x = np.vstack((p[:, :, 0].reshape(-1, p.shape[-1]), c[:, 0]))
        labels = np.r_[np.tile([1., 0.], len(p)), np.zeros(len(c))]
        prior = Predictor.fit(x, labels, .01)
        a, b = (p[:, side][:, [2,4,7]].reshape(-1, p.shape[-1]) for side in range(2))
        later = Predictor.fit(unit(a), unit((a-b) @ w.T), .2)
        return cls(first, prior, later)

    def decisions(self, rows):
        """Corroborate the existing decision with evidence at the preceding position."""
        flat = rows.reshape(-1, rows.shape[-1])
        h, s, _ = self.first.signals(flat)
        selected = (h*s > .30).reshape(rows.shape[:2])
        previous = np.zeros_like(selected)
        # Only evaluate predecessors with an eligible successor.
        ids = np.nonzero(selected[:, 1:])
        if len(ids[0]):
            previous[ids[0], ids[1]+1] = self.prior(rows[ids]) > .5
        return selected & previous

    def transport(self, rows, confirmed, budget, *, repeat=False, follow=True):
        """Apply the latest event only. Overlapping events never sum."""
        steps = np.arange(rows.shape[1])
        last = np.maximum.accumulate(np.where(confirmed, steps, -1), axis=1)
        live = (last>=0) & (steps-last <= self.horizon)
        active = live & ~confirmed
        w = self.first.weight
        out = np.zeros((*rows.shape[:2], len(w)), dtype=float)
        if confirmed.any():
            x = rows[confirmed]
            move = self.first.signals(x)[2] @ self.first.change
            size = np.minimum(np.linalg.norm(move,axis=1),budget*np.linalg.norm(x@w.T,axis=1))
            out[confirmed] = unit(move)*size[:,None]
        if follow and active.any():
            x = rows[active]
            if repeat:
                direction = unit(out[np.nonzero(active)[0], last[active]])
            else:
                direction = unit(self.later(unit(x)))
            amount = budget/np.sqrt(self.horizon) * np.linalg.norm(x@w.T,axis=1)
            out[active] = direction*amount[:,None]
        if not np.isfinite(out).all():
            raise ArithmeticError('Nonfinite correction')
        return out

    def correction(self, rows, budget=.005):
        """Return the displacement to subtract. Input is [batch, time, hidden]."""
        if np.iscomplexobj(rows) or not np.isfinite(budget) or not 0<=budget<=1:
            raise ValueError('Invalid rows or budget')
        x = np.asarray(rows, dtype=float)
        if (x.ndim!=3 or not x.shape[1] or x.shape[-1]!=self.first.weight.shape[1]
                or not np.isfinite(x).all()):
            raise ValueError('Complete, finite sequences of the fitted width required')
        return self.transport(x, self.decisions(x), budget)


def from_cache(root, tag):
    raw = np.load(root/f'{tag}-fit.npy',allow_pickle=False)
    w = np.load(root/f'{tag}-w.npy',allow_pickle=False)
    return TemporalChord.fit(raw[:128,15:].reshape(64,2,8,-1), raw[128:,15:], w)
