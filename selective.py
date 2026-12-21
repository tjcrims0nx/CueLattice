"""Fit a low-rank contrast edit with a protected reference and validation cutoff."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from ablate import fingerprint


@dataclass(frozen=True)
class Subspace:
    digest: str
    write: np.ndarray
    read: np.ndarray

    def apply(self, weight, strength=1.):
        if fingerprint(weight) != self.digest:
            raise ValueError("Patch does not match the original layer")
        if not 0 <= strength <= 1 or self.read.ndim != 2 or self.write.ndim != 2:
            raise ValueError("Invalid strength or patch shape")
        if (self.write.shape[1] != self.read.shape[1] or self.read.shape[0] != weight.shape[1]
                or self.write.shape[0] != weight.shape[0]):
            raise ValueError("Incompatible factors")
        out = weight.copy()
        # Bound temporary storage even for a large dense projection.
        for start in range(0,len(out),128):
            block = slice(start,start+128)
            out[block] = weight[block] - strength * (self.write[block] @ self.read.T)
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite patch")
        return out

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez_compressed(f,digest=self.digest,write=self.write,read=self.read)

    @classmethod
    def load(cls,path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['digest'].item(), data['write'], data['read'])


def observations(pairs,controls,width):
    p,c = np.asarray(pairs,dtype=float),np.asarray(controls,dtype=float)
    if (p.ndim != 3 or p.shape[1:] != (2,width) or len(p)<2 or c.ndim!=2
            or c.shape[1]!=width or len(c)<2 or not np.isfinite(c).all()
            or not np.isfinite(p).all() or not np.any(c)):
        raise ValueError("Need finite paired examples and controls with matching widths")
    return p,c


def directions(pairs):
    delta = pairs[:,0]-pairs[:,1]
    mean = delta.mean(0)
    norm = np.linalg.norm(mean)
    if norm <= 1e-9*max(np.linalg.norm(pairs)/np.sqrt(len(pairs)),1e-12):
        raise ValueError("No stable mean contrast")
    first = mean / norm
    residual = delta - np.outer(delta @ first,first)
    _,s,vh = np.linalg.svd(residual, full_matrices=False)
    keep = min(3, np.count_nonzero(s > 1e-8 * max(norm,s[0])))
    return np.column_stack([first,vh[:keep].T])


def inverse_metric(rows, rhs, ridge):
    # The overall scale cancels in the final constrained solve.
    lam = ridge * np.mean(rows**2) * len(rows)
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("Invalid regularization")
    if len(rows) < rows.shape[1]:
        gram = rows @ rows.T
        gram.flat[::len(gram)+1] += lam
        return rhs - rows.T @ np.linalg.solve(gram,rows @ rhs)
    gram = rows.T @ rows
    gram.flat[::len(gram)+1] += lam
    return np.linalg.solve(gram,rhs)


def candidates(weight,pairs,controls):
    """Build nested ranks with a shared solve for each ridge, preserving group B."""
    if weight.ndim!=2 or weight.dtype.kind!='f' or not np.isfinite(weight).all():
        raise ValueError("Use a finite floating-point matrix")
    p,c = observations(pairs,controls,weight.shape[1])
    basis = directions(p)
    anchor = p[:,1].mean(0)
    if np.linalg.norm(anchor)<1e-12:
        raise ValueError("Missing reference signal")
    constraints = np.column_stack([anchor/np.linalg.norm(anchor),basis])
    # Give the standard prompts and the matched reference prompts equal total mass.
    rows = np.vstack([c, p[:,1]*np.sqrt(len(c)/len(p))])
    digest = fingerprint(weight)
    # Project the mean contrast using the frozen weight without a full fp64 copy.
    writes = np.vstack([weight[i:i+128] @ basis for i in range(0,len(weight),128)])
    for ridge in (.005,.05,.5,5.):
        full = inverse_metric(rows,constraints,ridge)
        for rank in (1,2,4):
            if rank > basis.shape[1]:
                continue
            z = full[:,:rank+1]
            design = constraints[:,:rank+1]
            small = design.T @ z
            if np.linalg.cond(small) > 1e8:
                continue
            goal = np.eye(rank+1)[:,1:]
            read = z @ np.linalg.solve(small,goal)
            if not np.allclose(design.T@read,goal,atol=1e-7,rtol=1e-7):
                continue
            yield rank,ridge,Subspace(digest,writes[:,:rank],read)


def measure(weight,edited,pairs,controls):
    """Relative contrast remaining, reference drift and control drift."""
    p,c = observations(pairs,controls,weight.shape[1])
    return _metrics(p[:,0]@weight.T,p[:,1]@weight.T,c@weight.T,
                    p[:,0]@edited.T,p[:,1]@edited.T,c@edited.T)


def _metrics(a,b,c,aa,bb,cc):
    def ratio(num,den):
        norm = np.linalg.norm(den)
        if not np.isfinite(norm) or norm < 1e-10:
            raise ValueError("Undefined relative measurement")
        return float(np.linalg.norm(num)/norm)
    return dict(remaining=ratio((aa-bb).mean(0),(a-b).mean(0)),
                reference=ratio(bb-b,b),control=ratio(cc-c,c))


def select(weight,pairs,controls,validation,held_controls,*,max_drift=.1,
           min_reduction=.1,strength=1.,tolerance=.01):
    """Select on validation alone. A rejected edit returns None and a full audit."""
    if not (0 <= tolerance <= 1 and 0 < strength <= 1 and 0 <= max_drift <= 1 and 0 < min_reduction <= 1):
        raise ValueError("Invalid strength or acceptance criteria")
    p,c = observations(validation,held_controls,weight.shape[1])
    inputs = (p[:,0],p[:,1],c)
    # Reuse frozen projections across all candidates and strengths.
    baseline = [x @ weight.T for x in inputs]
    accepted,report = [],[]
    for rank,ridge,patch in candidates(weight,pairs,controls):
        dx = [(x @ patch.read) @ patch.write.T for x in inputs]
        for dose in (strength*.25,strength*.5,strength*.75,strength):
            metrics = _metrics(*baseline,*[y-dose*dy for y,dy in zip(baseline,dx)])
            safe = max(metrics['reference'],metrics['control']) <= max_drift
            passed = bool(safe and metrics['remaining'] <= 1-min_reduction)
            report.append(dict(rank=rank,ridge=ridge,strength=dose,eligible=passed,**metrics))
            if passed:
                accepted.append(((metrics['remaining'],metrics['control'],rank),patch,len(report)-1))
    if not accepted:
        return None,dict(selected=None,trials=report)
    # Among near-ties on the desired contrast prefer the smallest worst drift.
    best = min(row[0][0] for row in accepted)
    shortlist = [row for row in accepted if row[0][0] <= best + tolerance]
    def criterion(row):
        trial = report[row[2]]
        return max(trial['reference'],trial['control']), row[0]
    _,patch,index = min(shortlist,key=criterion)
    return patch,dict(selected=index,trials=report)
