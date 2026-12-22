"""Algebra, failure handling and independent small-dimensional checks."""
import unittest
import numpy as np
from balanced import fit, _geometry, _sphere


class BalancedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(800)
        self.w = rng.normal(size=(4, 12))
        self.p = rng.normal(size=(18, 2, 12))
        self.c = rng.normal(size=(15, 12))

    def test_constraints(self):
        w, p = self.w, self.p
        before = [x.copy() for x in (w, p, self.c)]
        d = (p[:, 0] - p[:, 1]).mean(0)
        h = p[:, 1].mean(0)
        for strength in (.01, .15, .5, 1.):
            e, info = fit(w, p, self.c, strength=strength)
            np.testing.assert_allclose(e @ d, (1 - strength) * (w @ d), atol=1e-10)
            np.testing.assert_allclose(e @ h, w @ h, atol=1e-10)
            np.testing.assert_allclose(e @ e.T, w @ w.T, atol=1e-10)
            self.assertEqual(np.linalg.matrix_rank(e - w, tol=1e-9), 1)
            self.assertLessEqual(info['lower_estimate'], info['objective'] + 1e-10)
        for x, old in zip((w, p, self.c), before):
            np.testing.assert_array_equal(x, old)

    def test_infeasible_anchor(self):
        p = self.p.copy()
        p[:, 0] = 2 * p[:, 1]
        with self.assertRaises(ValueError):
            fit(self.w, p, self.c)

    def test_bad_observations(self):
        for c in (self.c[:, :-1], self.c[:1], self.c * np.nan, self.c * 0):
            with self.assertRaises(ValueError):
                fit(self.w, self.p, c)
        for kw in (dict(strength=0.), dict(strength=1.1), dict(ridge=-1), dict(steps=0)):
            with self.assertRaises(ValueError):
                fit(self.w, self.p, self.c, **kw)

    def test_hard_case(self):
        z, _ = _sphere(np.diag([0., 2.]), np.array([0., 1.]), 1.)
        self.assertAlmostEqual(z[1], -.5)
        self.assertAlmostEqual(np.linalg.norm(z), 1.)

    def test_minimax_against_circle(self):
        # Construct a two-dimensional feasible plane and exhaustively sample it.
        w = np.eye(2, 5)
        p, c = self.p[:, :, :5].copy(), self.c[:, :5]
        p[:, 1] += np.eye(5)[4] - p[:, 1].mean(0)
        p[:, 0] = p[:, 1] + np.eye(5)[0]
        d, h = np.eye(5)[[0, 4]]
        center, basis, radius = _geometry(w, d, h, w @ d, 1.)
        theta = np.linspace(0, 2 * np.pi, 40001)
        reads = center[:, None] + radius * basis @ np.stack((np.cos(theta), np.sin(theta)))
        groups = [x / np.linalg.norm(x @ w.T) for x in (p[:, 1], c)]
        grid = np.maximum(*[np.sum((x @ reads)**2, axis=0) for x in groups])
        _, info = fit(w, p, c, ridge=0., steps=20)
        self.assertLessEqual(info['lower_estimate'], grid.min() + 1e-9)
        self.assertLessEqual(info['objective'], grid.min() + 1e-4)

    def test_more_steps_never_worsen_bound(self):
        small, large = [fit(self.w, self.p, self.c, steps=n)[1] for n in (3, 12)]
        self.assertLessEqual(large['objective'], small['objective'])
        self.assertGreaterEqual(large['lower_estimate'], small['lower_estimate'])


if __name__ == '__main__':
    unittest.main()
