"""Context-dependent, composable ablation on rows of a single activation matrix."""
from dataclasses import dataclass, replace
import numpy as np
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Chord:
    span: np.ndarray
    center: np.ndarray
    residuals: np.ndarray
    scale: float
    coefficients: np.ndarray
    background: np.ndarray
    mix: float

    @classmethod
    def fit(cls, pairs, controls, mix=1., ridge=.2):
        if np.iscomplexobj(pairs) or np.iscomplexobj(controls):
            raise ValueError('Real observations required')
        p = np.asarray(pairs, dtype=float)
        c = np.asarray(controls, dtype=float)
        if (p.ndim != 3 or p.shape[1] != 2 or len(p) < 3 or c.ndim != 2
                or c.shape[1] != p.shape[-1] or len(c) < 2 or not 0 <= mix <= 1
                or not 0 < ridge or not np.isfinite(ridge)
                or not np.isfinite(c).all() or not np.isfinite(p).all()):
            raise ValueError('Invalid activation panels or regularizer')
        a, b = p[:, 0], p[:, 1]
        delta = a - b
        _, singular, vt = np.linalg.svd(delta, full_matrices=False)
        r = int((singular > max(1e-12, singular[0] * 1e-10)).sum())
        if not 0 < r < p.shape[-1]:
            raise ValueError('Need nonzero contrasts and at least one remaining dimension')
        span = vt[:r].T
        # A component orthogonal to every training contrast identifies context.
        location = (a + b) / 2
        keys = location - (location @ span) @ span.T
        squared = cdist(keys, keys, 'sqeuclidean')
        scale = float(np.median(squared[np.triu_indices(len(a), 1)]))
        if scale < 1e-16:
            raise ValueError('Cannot distinguish contexts')
        # Predict the reference and displacement within the contrast span.
        target = np.hstack((b @ span, delta @ span))
        center = target.mean(0)
        kernel = np.exp(-squared / scale)
        coeff = np.linalg.solve(kernel + ridge * np.eye(len(p)), target - center)
        bg = np.vstack((b, c)) @ span
        cov = np.cov(bg, rowvar=False, ddof=0).reshape(r, r)
        cov.flat[::r + 1] += .1 * np.trace(cov) / r + 1e-10
        metric = np.linalg.solve(cov, np.eye(r))
        return cls(span, center, keys, scale, coeff, metric, float(mix))

    def localize(self, *, reference=False, direction=True):
        """Keep the global means and select which residuals can depend on context."""
        weights = self.coefficients.copy()
        rank = self.span.shape[1]
        if not reference:
            weights[:, :rank] = 0.
        if not direction:
            weights[:, rank:] = 0.
        return replace(self, coefficients=weights)

    def coordinates(self, x):
        if np.iscomplexobj(x):
            raise ValueError('Real observations required')
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.span) or not np.isfinite(x).all():
            raise ValueError('Expected finite activation rows of the fitted width')
        proj = x @ self.span
        keys = x - proj @ self.span.T
        kernel = np.exp(-cdist(keys, self.residuals, 'sqeuclidean') / self.scale)
        base, step = np.split(self.center + self.mix * (kernel @ self.coefficients), 2, axis=1)
        normal = step @ self.background
        den = np.sum(step * normal, axis=1)
        if not np.isfinite(den).all() or np.any(den < 1e-12):
            raise ValueError('Undefined local direction')
        height = np.sum((proj - base) * normal, axis=1) / den
        return height, step @ self.span.T

    def apply(self, x, strength, offset=0.):
        if not 0 <= strength <= 1 or not np.isfinite(offset):
            raise ValueError('Invalid strength')
        height, direction = self.coordinates(x)
        return np.asarray(x, dtype=float) - strength * np.maximum(height - offset, 0.)[:, None] * direction

    def bounded(self, x, weight, budget, offset=0.):
        """Move toward the local reference under a per-row output drift budget.

        Partial moves add in log(1 + budget) coordinates. At the reference
        boundary the displacement stops. This version assumes a bias-free map.
        """
        if (np.iscomplexobj(weight) or not np.isfinite(budget) or not 0 <= budget <= 1.
                or not np.isfinite(offset)):
            raise ValueError('Invalid weight, budget or offset')
        height, direction = self.coordinates(x)
        w = np.asarray(weight, dtype=float)
        if w.ndim != 2 or not len(w) or w.shape[1] != len(self.span) or not np.isfinite(w).all():
            raise ValueError('Incompatible weight')
        x = np.asarray(x, dtype=float)
        y, g = x @ w.T, direction @ w.T
        size = np.linalg.norm(y, axis=1)
        speed = np.linalg.norm(g, axis=1)
        parallel = np.divide(np.sum(y * g, axis=1), speed,
                             out=np.zeros_like(size), where=speed > 0)
        # Stable form of ||y|| sinh(t) - parallel (cosh(t) - 1), t = log1p(budget).
        distance = budget * (size - (size + parallel) * (budget / (2 * (1 + budget))))
        limit = np.divide(distance, speed, out=np.zeros_like(size), where=speed > 0)
        amount = np.minimum(np.maximum(height-offset, 0.), np.maximum(limit, 0.))
        out = x - amount[:, None] * direction
        if not np.isfinite(out).all():
            raise ArithmeticError('Nonfinite output')
        return out
