"""Causal indexing checks and a real checkpoint trace."""
import unittest
from benchmark_ablation import Tiny, windows, capture
from intervention import fit, intervene
from lagged import Lagged, sample
from evaluate import data
import numpy as np


class TimingTests(unittest.TestCase):
    def test_no_future_or_wraparound(self):
        net = Tiny()
        groups = data('cache/s-test-tokens.npz')[:4]
        p, c = capture(net, *windows(net, groups))
        gate = fit(net.w2[1], p, c, np.ones(len(p)))
        x = p[:7, 0][None, :, :]
        for lag in (1, 2, 4):
            edit = Lagged(gate, lag)
            out = edit(x)
            np.testing.assert_array_equal(out[:, :lag], 0)
            np.testing.assert_allclose(out[:, lag:], gate(x[:, :-lag]))
            np.testing.assert_allclose(edit(x[:, :5]), out[:, :5])
            np.testing.assert_array_equal(edit(x[:, :1]), 0)

    def test_aligned_delays(self):
        net = Tiny()
        for lag in (1, 2, 4):
            p, _ = sample(net, data('s-audit-tokens.npz')[:4], lag)
            changed = p[:, 0] != p[:, 1]
            np.testing.assert_array_equal(changed.sum(1), 1)
            self.assertTrue(changed[:, -lag-1].all())

    def test_model_prefix_invariance(self):
        net = Tiny()
        groups = data('cache/s-test-tokens.npz')[:4]
        raw = windows(net, groups)
        p, c = capture(net, *raw)
        edit = Lagged(fit(net.w2[1], p, c, np.ones(len(p))), 1)
        seq = np.column_stack((np.ones(8, int), raw[0][:8, 0], np.ones(8, int)))
        before = net.forward(seq)
        with intervene(net, edit):
            after = net.forward(seq)
            np.testing.assert_allclose(after[:, :-1], net.forward(seq[:, :-1]), atol=1e-5)
        self.assertFalse(np.array_equal(before[:, -1], after[:, -1]))


if __name__ == '__main__':
    unittest.main()
