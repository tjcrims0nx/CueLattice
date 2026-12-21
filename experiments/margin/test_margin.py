"""Numerical checks and an integration test on the actual 260K checkpoint."""
import unittest
from benchmark_ablation import Tiny, capture, windows
from evaluate import data, fit_panel
from intervention import risk, fit, intervene, probe
from transfer import samples
import numpy as np
from scipy.special import log_softmax


class MarginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Tiny()
        cls.source = data('cache/s-test-tokens.npz')
        cls.raw, ctrl = windows(cls.net, cls.source[:4])
        cls.p, cls.c = capture(cls.net, cls.raw, ctrl)
        cls.w = cls.net.w2[1]
        cls.ones = np.ones(len(cls.p))
        cls.flat = fit(cls.w, cls.p, cls.c, cls.ones)

    def test_budget_and_background(self):
        for costs in (self.ones, np.linspace(1., 9., len(self.p))):
            alt = fit(self.w, self.p, self.c, costs)
            amounts = alt.amount(self.p[:, 0])
            self.assertAlmostEqual(amounts.mean(), .15, places=10)
            self.assertLessEqual(amounts.max(), .30)
            np.testing.assert_array_equal(alt(self.p[:, 1]), 0)
            np.testing.assert_array_equal(alt(self.c), 0)
            delta = (self.p[:, 0].astype(float) - self.p[:, 1]).mean(0)
            np.testing.assert_allclose(alt(self.p[:, 0]).mean(0), .15 * (self.w @ delta),
                                       atol=1e-10)

    def test_vectorized_matches_single(self):
        a = self.flat(self.p)
        for x, y in zip(self.p[:8], a):
            np.testing.assert_allclose(self.flat(x), y, atol=1e-12)

    def test_incumbent_loses_to_new_challenger(self):
        base = log_softmax(np.array([[1., .99, .8]] * 2), axis=1)
        tilted = base.copy()
        tilted[1] = log_softmax([1., .99, 2.])
        scores = risk(base, tilted)
        self.assertEqual(scores[0], 1.)
        self.assertEqual(scores[1], 9.)

    def test_degenerate_rejected(self):
        for p, c, costs in [(self.p * 0, self.c, self.ones),
                            (self.p, self.c[:1], self.ones),
                            (self.p, self.c, self.ones * np.nan),
                            (self.p, self.c, self.ones[:-1]),
                            (self.p, self.p[:, 0], self.ones)]:
            with self.assertRaises(ValueError):
                fit(self.w, p, c, costs)

    def test_restore_on_exception(self):
        before = self.net.w2
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with intervene(self.net, self.flat):
                raise RuntimeError('deliberate')
        self.assertIs(self.net.w2, before)

    def test_real_probe_and_intervention(self):
        base = self.net.forward(self.raw[:8, 0])
        before = self.net.w2
        costs = probe(self.net, self.raw[:, 0], self.flat.write, .15)
        self.assertGreater(np.ptp(costs), 0)
        with intervene(self.net, fit(self.w, self.p, self.c, costs)):
            edited = self.net.forward(self.raw[:8, 0])
        self.assertFalse(np.array_equal(edited, base))
        self.assertIs(self.net.w2, before)
        np.testing.assert_array_equal(self.net.forward(self.raw[:8, 0]), base)

    def test_held_out_cannot_affect_fit(self):
        a, _ = fit_panel(self.net, self.source)
        x = self.source.copy()
        x[6:] = x[6:][::-1]
        b, _ = fit_panel(self.net, x)
        for name in a:
            np.testing.assert_array_equal(a[name](self.p), b[name](self.p))

    def test_prefix_pairing(self):
        pairs, _ = samples(self.net, self.source, ' the', ' a')
        np.testing.assert_array_equal(pairs[:, 0, :-1], pairs[:, 1, :-1])
        self.assertTrue(np.all(pairs[:, 0, -1] != pairs[:, 1, -1]))


if __name__ == '__main__':
    unittest.main()
