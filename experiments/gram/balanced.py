"""Experimental rank-one ablation with fixed row Gram and protected mean.

The dense decompositions are intended for small matrices. No model I/O.
"""

import numpy as np
from scipy.optimize import brentq


def _sphere(H, g, radius):
    """Minimize z'Hz + 2g'z on a sphere. Return z and the Lagrange shift."""
    if not radius:
        return np.zeros_like(g), 0.
    e, v = np.linalg.eigh(H)
    b = v.T @ g
    a = e - e[0]
    scale = max(float(a[-1]), float(np.linalg.norm(b)) / radius, 1e-30)
    a, b = a / scale, b / scale
    flat = a < 1e-12
    # A singular optimum can leave unused radius in the lowest eigenspace.
    if np.linalg.norm(b[flat]) <= 1e-12 * radius:
        x = np.divide(-b, a, out=np.zeros_like(b), where=~flat)
        if np.linalg.norm(x) <= radius:
            x[0] = np.sqrt(max(0., radius**2 - x @ x))
            return v @ x, -e[0]
    t = brentq(lambda t: np.linalg.norm(b / (a + t)) - radius,
               1e-16, 2., xtol=1e-16)
    x = -b / (a + t)
    return v @ (x * (radius / np.linalg.norm(x))), t * scale - e[0]


def _geometry(w, d, h, y, strength):
    # For W' = W - y r.T, equal row Gram requires Wr parallel to y
    # and ||r - pole|| = ||pole||. Intersect with two linear constraints.
    pole = (w.T @ y) / (y @ y)
    perp = w - np.outer(y, pole)
    A = np.vstack((perp / np.linalg.norm(w), d, h))
    b = np.zeros(len(A))
    b[-2] = strength
    u, s, vt = np.linalg.svd(A, full_matrices=True)
    k = int(np.sum(s > s[0] * 1e-11))
    center = pole + vt[:k].T @ ((u[:, :k].T @ (b - A @ pole)) / s[:k])
    basis = vt[k:].T
    r2 = pole @ pole - (center - pole) @ (center - pole)
    if np.linalg.norm(A @ center - b) > 1e-9 or r2 < -1e-10 or not basis.shape[1]:
        raise ValueError('No free feasible sphere')
    return center, basis, np.sqrt(max(0., r2))


def fit(weight, pairs, controls, *, strength=1., ridge=.03, steps=8):
    """Fit a dense float64 diagnostic. pairs[:, 1] is the reference group.

    Solve each strength independently. Interpolation breaks the Gram condition.
    Reject ill-conditioned or infeasible edits. No checkpoint is modified.
    """
    if any(np.iscomplexobj(x) for x in (weight, pairs, controls)):
        raise ValueError('Real inputs required')
    w, p, c = [np.asarray(x, dtype=np.float64) for x in (weight, pairs, controls)]
    if (w.ndim != 2 or not 0 < w.shape[0] < w.shape[1] or p.ndim != 3
            or p.shape[1:] != (2, w.shape[1]) or len(p) < 2 or c.ndim != 2
            or c.shape[1] != w.shape[1] or len(c) < 2 or not np.isfinite(ridge)
            or not 0 < strength <= 1 or ridge < 0 or not isinstance(steps, int)
            or not 1 <= steps <= 24 or any(not np.isfinite(t).all() for t in (w, p, c))):
        raise ValueError('Invalid matrix, observations or settings')
    d = (p[:, 0] - p[:, 1]).mean(0)
    h = p[:, 1].mean(0)
    if np.linalg.norm(d) < 1e-12 or np.linalg.norm(h) < 1e-12:
        raise ValueError('Degenerate mean or contrast')
    d /= np.linalg.norm(d)
    h /= np.linalg.norm(h)
    y = w @ d
    if np.linalg.norm(y) < 1e-12:
        raise ValueError('No output contrast')
    center, basis, radius = _geometry(w, d, h, y, strength)

    def group(x):
        norm = np.linalg.norm(x @ w.T)
        if norm < 1e-12:
            raise ValueError('Degenerate protected group')
        return x * (np.linalg.norm(y) / norm)

    groups = [group(x) for x in (p[:, 1], c)]
    lam = ridge * sum(np.sum(x * x) for x in groups) / (2 * len(d))
    mats = []
    for x in groups:
        A = x @ basis
        mats.append((A.T @ A, A.T @ (x @ center)))

    lo, hi = 0., 1.
    best, lower = None, -np.inf
    for _ in range(steps):
        t = (lo + hi) / 2
        H = t * mats[0][0] + (1 - t) * mats[1][0]
        g = t * mats[0][1] + (1 - t) * mats[1][1] + lam * (basis.T @ center)
        z, shift = _sphere(H, g, radius)
        read = center + basis @ z
        cost = [np.linalg.norm(x @ read)**2 for x in groups]
        penalty = lam * (read @ read)
        score = max(cost) + penalty
        # The weighted minimum bounds the minimax objective from below.
        # The residual correction uses the diameter 2R of the sphere.
        residual = np.linalg.norm(H @ z + shift * z + g)
        bound = t * cost[0] + (1 - t) * cost[1] + penalty - 4 * radius * residual
        lower = max(lower, bound)
        if best is None or score < best[0]:
            best = (score, read, t)
        if cost[0] > cost[1]:
            lo = t
        else:
            hi = t

    score, read, t = best
    edited = w - np.outer(y, read)
    info = dict(
        gram=float(np.linalg.norm(edited @ edited.T - w @ w.T) / np.linalg.norm(w @ w.T)),
        anchor=float(np.linalg.norm((edited - w) @ h) / np.linalg.norm(w)),
        residual=float(np.linalg.norm(edited @ d - (1 - strength) * y) / np.linalg.norm(y)),
        mix=t, objective=float(score), lower_estimate=float(lower),
        relative_gap=float(max(0., score - lower) / max(score, 1e-30)),
    )
    if (not np.isfinite(edited).all() or not np.isfinite(list(info.values())).all()
            or max(info[k] for k in ('gram', 'anchor', 'residual')) > 1e-8):
        raise ArithmeticError('Edit failed verification')
    return edited, info
