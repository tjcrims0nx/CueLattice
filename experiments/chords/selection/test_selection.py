import unittest
import numpy as np
from bounds import limit
from compare import alternatives
from selective_chord import SelectiveChord


class TestSelectiveChord(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(713)
        a = rng.normal(size=(24, 36))
        b = a + rng.normal(size=(24, 36))*.4
        self.p = np.stack((a,b), axis=1)
        self.c = rng.normal(size=(19,36))
        self.x = np.vstack((a,b,self.c))
        self.w = rng.normal(size=(13,36))
        self.m = SelectiveChord.fit(self.p, self.c, self.w)

    def test_previous_projection_parity(self):
        prior = next(fn for k,a,fn in alternatives(self.p,self.c) if k=='kernel' and a==.2)
        old = self.m.chord.localize()
        active = np.any(old.bounded(self.x, self.w, .005)!=self.x, axis=1)
        expected = limit(self.x, prior(self.x), self.w, .005) @ self.w.T
        expected[~active] = 0.
        np.testing.assert_allclose(expected, self.m.correction(self.x, mode='previous'), atol=1e-11)

    def test_gate_and_nonzero_effect(self):
        h, s, _ = self.m.signals(self.x)
        actual = self.m.correction(self.x)
        np.testing.assert_array_equal(np.any(actual!=0,axis=1), h*s>.30)
        self.assertTrue(np.any(actual[:24]))
        self.assertFalse(np.any(actual[-19:]))
        self.assertTrue(np.all((h>=0)&(h<=1)))

    def test_bounds_and_null_projection(self):
        for mode in ('previous','product','height','support'):
            for eps in (0.,.0001,.005,.5):
                v = self.m.correction(self.x, eps, mode=mode)
                self.assertTrue(np.all(np.linalg.norm(v,axis=1) <=
                                       eps*np.linalg.norm(self.x@self.w.T,axis=1)+1e-12))
        null = SelectiveChord.fit(self.p,self.c,0*self.w)
        self.assertFalse(np.any(null.correction(self.x)))

    def test_batch_and_future_independence(self):
        x = self.x[:60].reshape(3,20,-1).astype(np.float32)
        before = x.copy()
        whole = self.m.correction(x)
        np.testing.assert_array_equal(x,before)
        self.assertEqual(whole.shape,(3,20,13))
        np.testing.assert_allclose(self.m.correction(x[:,:4]),whole[:,:4],atol=1e-11)
        np.testing.assert_allclose(self.m.correction(x[::-1]),whole[::-1],atol=1e-11)

    def test_invalid_inputs(self):
        for eps in [-.1,1.1,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                self.m.correction(self.x, eps)
        for x in [self.x[0], self.x[:,1:], self.x*1j, self.x*np.nan]:
            with self.assertRaises(ValueError):
                self.m.correction(x)
        with self.assertRaises(ValueError):
            self.m.correction(self.x, mode='other')
        with self.assertRaises(ValueError):
            SelectiveChord.fit(self.p,self.c,self.w[:,1:])


if __name__=='__main__':
    unittest.main()
