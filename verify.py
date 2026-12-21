"""Mechanical checks on real transformer projections. No behavioral benchmark."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name] = '1'
import sys
from pathlib import Path
import tempfile
import json
from ablate import fit, contrasts, Edit, fingerprint, np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from larger import Large, Tiny


def check(tag, model):
    with np.load(root/'cache'/(tag+'-test-tokens.npz'), allow_pickle=False) as z:
        rows = z['x'].reshape(-1,41)[:256,:16]
    seq = np.column_stack((np.ones(len(rows),dtype=int),rows))
    class Capture:
        def __init__(self, base):
            self.base = base
        def __getitem__(self, layer):
            if layer != 1:
                return self.base[layer]
            class Matrix:
                @property
                def T(self):
                    return self
                __array_priority__ = 1000
                def __rmatmul__(self, value):
                    captured.append(value[:, -1].copy())
                    return value @ saved[1].T
            return Matrix()
    saved = model.w2
    captured = []
    model.w2 = Capture(saved)
    try:
        baseline = model.forward(seq)[:, -1]
    finally:
        model.w2 = saved
    assert len(captured)==1
    x = captured[0].astype(float)
    # Deliberately arbitrary grouping for linear algebra checks ONLY.
    # The book rows have no known two-factor behavior labels.
    groups = x[:64].reshape(16,4,-1)
    controls = x[64:192]
    holdout = x[192:]
    w = saved[1]
    d = contrasts(groups)
    edit = fit(w,groups,controls)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'patch.npz'
        edit.save(path)
        loaded = Edit.load(path)
        np.testing.assert_array_equal(edit.apply(w), loaded.apply(w))
    before = d @ w.T
    scale = np.linalg.norm(before[-1])
    assert scale > 0
    errors = []
    for strength in (0., 0.5, 1.):
        updated = loaded.apply(w,strength)
        expected = before.copy()
        expected[-1] *= 1-strength
        errors.append(float(np.linalg.norm(d@updated.T-expected)/scale))
        assert errors[-1] < 1e-5
    for bad in [lambda: edit.apply(updated), lambda: edit.apply(w,1.1),
                lambda: fit(w,groups[:,[0,1,0,1]],controls)]:
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError('Invalid operation accepted')
    # Check the alternate covariance solve against the defining equations.
    a = edit.read
    grad = controls.T@(controls@a)/len(controls) + .05*np.mean(controls**2)*a
    projected = d.T @ np.linalg.lstsq(d.T,grad,rcond=None)[0]
    assert np.linalg.norm(grad-projected) <= 1e-6*np.linalg.norm(grad)
    narrow = min(32,w.shape[1])
    small = fit(w[:,:narrow],groups[:,:,:narrow],controls[:,:narrow])
    np.testing.assert_allclose(d[:,:narrow]@small.read,[0,0,0,1],atol=1e-7)
    model.w2 = saved.copy()
    model.w2[1] = updated
    try:
        altered = model.forward(seq[192:])[:, -1]
    finally:
        model.w2 = saved
    restored = model.forward(seq[192:])[:, -1]
    np.testing.assert_allclose(restored,baseline[192:],rtol=1e-5,atol=1e-5)
    assert fingerprint(w)==edit.digest and not np.array_equal(altered,restored)
    # Compare with ordinary rank-one orthogonal removal at this same layer.
    v = d[-1]
    ortho = w - np.outer(w@v,v)/(v@v)
    def drift(matrix):
        return float(np.linalg.norm(holdout@(matrix-w).T)/np.linalg.norm(holdout@w.T))
    return dict(shape=list(w.shape),relative_constraint_errors=errors,
                relative_drift_on_other_rows=drift(updated),
                orthogonal_relative_drift=drift(ortho),
                downstream_change=float(np.linalg.norm(altered-restored)/np.linalg.norm(restored)),
                restored_max_error=float(np.max(abs(restored-baseline[192:]))),
                original_unchanged=True)

print(json.dumps({name:check(tag,cls()) for name,tag,cls in
                  [('260K','s',Tiny),('15M','l',Large)]},indent=2))
