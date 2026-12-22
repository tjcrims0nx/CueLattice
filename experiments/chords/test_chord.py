"""Check geometry, calibration isolation and the one-dimensional special case."""
import unittest
import numpy as np
from chord import Chord
from compare import BUDGET, score, select


class ChordTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(722)
        self.p = r.normal(size=(18, 2, 28))
        self.c = r.normal(size=(24, 28))
        self.x = r.normal(size=(17, 28))
        self.w = r.normal(size=(9, 28))
        self.m = Chord.fit(self.p, self.c)

    def test_equal_keys_for_training_pair(self):
        q = self.m.span
        keys = self.p - (self.p @ q) @ q.T
        np.testing.assert_allclose(keys[:, 0], keys[:, 1], atol=1e-12)

    def test_repeated_edit_and_partial_composition(self):
        for offset in (0., .25, .5):
            apply = lambda x, t: self.m.apply(x, t, offset)
            full = apply(self.x, 1.)
            self.assertGreater(np.linalg.norm(full-self.x), 0.)
            np.testing.assert_allclose(apply(full, 1.), full, atol=1e-11)
            np.testing.assert_allclose(apply(apply(self.x, .6), .3), apply(self.x, .72), atol=1e-11)

    def test_context_is_preserved(self):
        q = self.m.span
        delta = self.x - self.m.apply(self.x, .7)
        np.testing.assert_allclose(delta, (delta @ q) @ q.T, atol=1e-11)
        h, d = self.m.coordinates(self.x)
        j, e = self.m.coordinates(self.x - .7*d)
        np.testing.assert_allclose(j, h-.7, atol=1e-11)
        np.testing.assert_allclose(d, e, atol=1e-11)

    def test_localization(self):
        m = self.m.localize()
        fixed = self.m.localize(direction=False)
        original = self.m.coordinates(self.x)
        local = m.coordinates(self.x)
        np.testing.assert_allclose(original[1], local[1])
        self.assertGreater(np.linalg.norm(original[0]-local[0]), 1e-6)
        np.testing.assert_allclose(fixed.apply(self.x, .7), Chord.fit(self.p, self.c, mix=0.).apply(self.x, .7))
        np.testing.assert_allclose(self.m.localize(reference=True).apply(self.x, .7), self.m.apply(self.x, .7))
        np.testing.assert_allclose(m.bounded(m.bounded(self.x, self.w, .2), self.w, .1),
                                   m.bounded(self.x, self.w, .32), rtol=1e-11, atol=1e-11)

    def test_basis_rotation(self):
        rng = np.random.default_rng(1021)
        q = np.linalg.qr(rng.normal(size=(28, 28)))[0]
        other = Chord.fit(self.p @ q, self.c @ q).localize()
        a = self.m.localize().bounded(self.x, self.w, .05)
        b = other.bounded(self.x @ q, self.w @ q, .05)
        np.testing.assert_allclose(a @ q, b, rtol=1e-11, atol=1e-11)

    def test_nonconstant_direction(self):
        _, d = self.m.coordinates(self.x)
        self.assertGreater(np.linalg.matrix_rank(d, tol=1e-7), 1)

    def test_closed_form(self):
        b = np.column_stack((np.zeros(8), np.arange(8.)))
        p = np.stack((b+[1., 0.], b), axis=1)
        m = Chord.fit(p, b)
        x = np.array([[-3., 1.], [.4, 2.], [3., 7.]])
        np.testing.assert_allclose(m.apply(x, .5, .5), [[-3, 1], [.4, 2], [1.75, 7]])

    def test_no_batch_dependence_or_mutation(self):
        old = self.x.copy()
        whole = self.m.apply(self.x, .37)
        small = np.vstack([self.m.apply(x[None], .37) for x in self.x])
        np.testing.assert_allclose(whole, small, atol=1e-12)
        np.testing.assert_array_equal(old, self.x)

    def test_rank_rejection(self):
        b = np.zeros((3, 3))
        with self.assertRaises(ValueError):
            Chord.fit(np.stack((np.eye(3), b), axis=1), b)
        with self.assertRaises(ValueError):
            Chord.fit(self.p*0, self.c)

    def test_validation_budget(self):
        validation = self.p[::-1].copy() + .02
        choices = select(self.w, self.p, self.c, validation, self.x)
        for _, _, _, fn in choices.values():
            v = score(self.w, validation, self.x, fn)
            self.assertLessEqual(max(v['control'], v['reference']), BUDGET + 1e-10)

    def test_collinear_and_null_projection(self):
        b = np.column_stack((np.zeros(8), np.arange(8.)))
        m = Chord.fit(np.stack((b+[1., 0.], b), axis=1), b)
        x = np.array([[3., 1.], [0., 2.]])
        np.testing.assert_allclose(m.bounded(x, [[1., 0.]], .5), [[2., 1.], [0., 2.]])
        np.testing.assert_array_equal(m.bounded(x, [[0., 1.]], .5), x)
        b[:, 0] = -4.
        m = Chord.fit(np.stack((b+[1., 0.], b), axis=1), b)
        np.testing.assert_allclose(m.bounded([[-3., 1.]], [[1., 0.]], .1), [[-3.3, 1.]])
        np.testing.assert_allclose(m.bounded([[-3., 1.]], [[1., 0.]], .8), [[-4., 1.]])

    def test_bounded_composition(self):
        for offset in (0., .25, .5):
            edit = lambda x, budget: self.m.bounded(x, self.w, budget, offset)
            np.testing.assert_array_equal(edit(self.x, 0.), self.x)
            once = edit(self.x, .32)
            twice = edit(edit(self.x, .1), .2)
            np.testing.assert_allclose(once, twice, atol=1e-11, rtol=1e-11)
            norm = lambda z: np.linalg.norm(z @ self.w.T, axis=1)
            drift = norm(self.x-once)
            self.assertTrue(np.any(drift > 0))
            self.assertTrue(np.all(drift <= .32*norm(self.x) + 1e-12))

    def test_invalid_bounds(self):
        for b in (-1., 1.01, np.inf, np.nan):
            with self.assertRaises(ValueError):
                self.m.bounded(self.x, self.w, b)
        for w in (self.w[:, :-1], self.w*1j, self.w*np.nan, self.w[:0], self.w[0]):
            with self.assertRaises(ValueError):
                self.m.bounded(self.x, w, .1)

    def test_invalid_inputs(self):
        for x in [self.x * np.nan, self.x[:, :-1], self.x * 1j]:
            with self.assertRaises(ValueError):
                self.m.apply(x, .3)
        for s in [-.1, np.nan, 1.1]:
            with self.assertRaises(ValueError):
                self.m.apply(self.x, s)


if __name__ == '__main__':
    unittest.main()
