import unittest
import numpy as np
from temporal import TemporalChord
from trajectories import Tiny, windows, data, trace
from capture_sequences import capture


class TemporalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(341)
        self.p = rng.normal(size=(12,2,8,32))
        self.c = rng.normal(size=(13,8,32))
        self.w = rng.normal(size=(11,32))
        self.m = TemporalChord.fit(self.p,self.c,self.w)
        self.x = rng.normal(size=(12,18,32))
        self.x[:,:8] = self.p[:,0]

    def test_full_prefix_replay(self):
        original = self.x.copy()
        whole = self.m.correction(self.x)
        self.assertGreater(np.linalg.norm(whole[:,1]),0.)
        for end in (1,2,5,11,13):
            np.testing.assert_allclose(self.m.correction(self.x[:,:end]),whole[:,:end],atol=1e-10)
        np.testing.assert_allclose(self.m.correction(self.x[::-1]),whole[::-1],atol=1e-10)
        np.testing.assert_array_equal(self.x,original)

    def test_single_event_budget_and_expiry(self):
        events = np.zeros(self.x.shape[:2],bool)
        events[:,1] = True
        out = self.m.transport(self.x,events,.005)
        self.assertFalse(np.any(out[:,12:]))
        self.assertGreater(np.linalg.norm(out[:,11]),0.)
        ratio = np.linalg.norm(out,axis=-1)/np.linalg.norm(self.x@self.w.T,axis=-1)
        self.assertLessEqual(ratio.max(),.005+1e-12)
        self.assertTrue(np.all((ratio**2).sum(1)<=2*.005**2+1e-12))

    def test_overlapping_events(self):
        flag = np.zeros(self.x.shape[:2],bool)
        flag[:,[1,4]] = True
        both = self.m.transport(self.x,flag,.005)
        flag[:,1] = False
        last = self.m.transport(self.x,flag,.005)
        np.testing.assert_allclose(both[:,4:],last[:,4:],atol=1e-11)
        self.assertFalse(np.any(self.m.correction(self.x,0.)))

    def test_unseen_lags_excluded(self):
        p = self.p.copy()
        p[:,:,[3,5,6]] += 300
        other = TemporalChord.fit(p,self.c,self.w)
        np.testing.assert_array_equal(other.correction(self.x),self.m.correction(self.x))

    def test_invalid(self):
        for x in [self.x[0],self.x[:,:0],self.x*1j,self.x*np.nan,self.x[:,:,:-1]]:
            with self.assertRaises(ValueError):
                self.m.correction(x)
        for b in [-.1,1.1,np.inf,np.nan]:
            with self.assertRaises(ValueError):
                self.m.correction(self.x,b)
        with self.assertRaises(ValueError):
            TemporalChord.fit(self.p[:,:,:7],self.c,self.w)

    def test_real_checkpoint_trace(self):
        net = Tiny()
        stock = net.w2
        p, c = windows(net,data('s-audit-tokens.npz')[:4])
        x = capture(net,p,c)
        a,b = trace(net,p,c)
        self.assertIs(stock,net.w2)
        np.testing.assert_array_equal(x[:128,16:].reshape(a.shape),a)
        np.testing.assert_array_equal(x[128:,16:],b)
        np.testing.assert_array_equal(x[:128:2,:15],x[1:128:2,:15])


if __name__=='__main__':
    unittest.main()
