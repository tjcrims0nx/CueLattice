"""CueLattice ablation prototype. Input arrays are captured BEFORE a linear map.

Run python ablate.py observations.npz patch.npz to produce a reversible edit.
Supply weight [output,input], groups [items,4,input], controls [rows,input].
No model loading, optimization on test outcomes, or network calls.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
import numpy as np


def fingerprint(w):
    a = np.ascontiguousarray(w)
    return sha256(str((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()


def contrasts(groups):
    """Return rows for intercept, first cue, second cue and joint effect."""
    x = np.asarray(groups, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 4 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need finite matched observations [items, 4, width]")
    design = np.array([[1,1,1,1],[-1,-1,1,1],[-1,1,-1,1],[1,-1,-1,1]])
    return design @ x.mean(axis=0) / 4


@dataclass(frozen=True)
class Edit:
    digest: str
    write: np.ndarray
    read: np.ndarray

    def apply(self, weight, strength=1.0):
        """Return a new matrix. Restore by discarding it and reusing the original."""
        if not 0 <= strength <= 1 or not np.isfinite(strength):
            raise ValueError("Strength must be in [0, 1]")
        if fingerprint(weight) != self.digest:
            raise ValueError("Wrong base matrix or already edited")
        if (self.write.shape != (weight.shape[0],) or self.read.shape != (weight.shape[1],)
                or not np.isfinite(self.read).all() or not np.isfinite(self.write).all()):
            raise ValueError("Malformed patch")
        if strength == 0:
            return weight.copy()
        out = (weight.astype(float) - strength*np.outer(self.write, self.read)).astype(weight.dtype)
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite edited weight")
        return out

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, digest=self.digest, write=self.write, read=self.read)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(str(data['digest'].item()), data['write'], data['read'])


def fit(weight, groups, controls, ridge=0.05):
    """Cancel the mean joint direction while preserving the three other means.

    Minimize mean((controls @ a)**2) + lambda*||a||²
    subject to D @ a = [0, 0, 0, 1]. Apply W' = W - (W d) a^T.
    """
    w = np.asarray(weight)
    if w.ndim != 2 or w.dtype.kind != 'f' or not np.isfinite(w).all():
        raise ValueError("Expected a finite floating-point matrix")
    d = contrasts(groups)
    x = np.asarray(controls, dtype=float)
    if (d.shape[1] != w.shape[1] or x.ndim != 2 or x.shape[1] != w.shape[1]
            or not len(x) or not np.isfinite(x).all() or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Incompatible width, control data or ridge")
    energy = np.mean(x*x)
    lengths = np.linalg.norm(d, axis=1)
    if energy <= 0 or min(lengths) <= 1e-10 * max(lengths):
        raise ValueError("Degenerate intervention or controls")
    unit = d / lengths[:, None]
    penalty = ridge * energy
    # Use the smaller of the sample-space and feature-space systems.
    if len(x) < x.shape[1]:
        gram = x @ x.T
        gram.flat[::len(gram)+1] += len(x)*penalty
        basis = unit.T - x.T @ np.linalg.solve(gram, x @ unit.T)
    else:
        gram = x.T @ x / len(x)
        gram.flat[::len(gram)+1] += penalty
        basis = np.linalg.solve(gram, unit.T)
    small = unit @ basis
    if np.linalg.cond(small) > 1e9:
        raise ValueError("Joint effect cannot be separated reliably")
    target = np.array([0., 0., 0., 1.])
    a = basis @ np.linalg.solve(small, target / lengths)
    if not np.allclose(d @ a, target, atol=1e-7, rtol=1e-7):
        raise ArithmeticError("Constraint check failed")
    return Edit(fingerprint(w), w.astype(float) @ d[-1], a)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observations')
    parser.add_argument('patch')
    args = parser.parse_args()
    with np.load(args.observations, allow_pickle=False) as data:
        edit = fit(data['weight'], data['groups'], data['controls'])
    edit.save(args.patch)
