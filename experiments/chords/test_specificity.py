"""Checks on a synthetic geometry and on the actual small-model trace."""
import unittest
import numpy as np
from benchmark_ablation import capture
from trajectories import Tiny, data, windows, trace, fit_data, TRAIN
from specificity import Radial, metrics


class SpecificityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(401)
        self.model = Radial.fit(rng.normal(size=(9, 2, 21)), rng.normal(size=(15, 21)))
        self.x = rng.normal(size=(40, 21))
        self.w = rng.normal(size=(11, 21))

    def test_size_only(self):
        out = metrics(self.x, .995*self.x, 15)
        self.assertAlmostEqual(out['paired'], .005)
        self.assertAlmostEqual(out['angular'], 0.)
        self.assertAlmostEqual(out['excess'], 0.)

    def test_targeted_change(self):
        rng = np.random.default_rng(24)
        a = self.x[:15]
        b = a+.1*rng.normal(size=a.shape)
        start = np.vstack((np.stack((a, b), axis=1).reshape(30, -1), self.x[30:]))
        end = start.copy()
        end[:30:2] = b
        result = metrics(start, end, 15)
        self.assertAlmostEqual(result['angular'], 1.)
        self.assertGreater(result['excess'], .8)

    def test_radial_bound(self):
        m = self.model
        a = m.bounded(self.x, self.w, .125)
        b = m.bounded(a, self.w, .2)
        c = m.bounded(self.x, self.w, .35)
        np.testing.assert_allclose(b, c, atol=1e-11)
        drift = np.linalg.norm((a-self.x)@self.w.T, axis=1)
        self.assertTrue(np.all(drift <= .125*np.linalg.norm(self.x@self.w.T, axis=1)+1e-11))
        self.assertGreater(drift.max(), 0.)

    def test_radial_reference(self):
        m = self.model
        a = m.apply(self.x, .5)
        h, v = m.coordinates(self.x)
        half, u = m.coordinates(a)
        np.testing.assert_allclose(half, h/2, atol=1e-11)
        np.testing.assert_allclose(u, v, atol=1e-11)
        full = m.apply(a, 1.)
        np.testing.assert_allclose(m.apply(full, 1.), full, atol=1e-11)

    def test_trace_matches_prefix(self):
        net = Tiny()
        weights = net.w2
        p, c = windows(net, data('s-audit-tokens.npz')[:4])
        np.testing.assert_array_equal(np.sum(p[:, 0] != p[:, 1], axis=1), 1)
        a, b = trace(net, p, c)
        self.assertIs(net.w2, weights)
        x, y = capture(net, p[:, :, :16], c[:, :16])
        np.testing.assert_allclose(a[:, :, 0], x, atol=1e-5)
        np.testing.assert_allclose(b[:, 0], y, atol=1e-5)
        for mode, targets, controls in fit_data(a, b):
            self.assertEqual(targets.shape, x.shape)
            self.assertEqual(controls.shape, y.shape)
            if mode == 'interleaved':
                for i, pair in enumerate(targets):
                    np.testing.assert_array_equal(pair, a[i, :, TRAIN[i%3]-1])


if __name__ == '__main__':
    unittest.main()
