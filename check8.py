"""Verify the frozen summaries and run an end-to-end replay from public token inputs."""
from evaluate8 import verify, ROOT, OUT, score, summarize, Calibrated, np, json
from data7 import tokens
from rank8 import candidates, apply, router, corrected, combine
from fit8 import objective
import unittest, sys

def replay(tag):
    m = Calibrated(tag)
    x = tokens(tag,'fresh8').reshape(-1,41)
    with np.load(OUT/(tag+'-scores8.npz')) as z:
        expected = z['v08'].reshape(-1,2)
    actual = np.empty_like(expected)
    for k in range(8,41):
        rows = x[k-8::33]
        pred = np.concatenate([m.forward(a[:,40-k:40]) for a in np.split(rows,4)])
        np.testing.assert_allclose(pred.sum(1),1,atol=1e-10)
        actual[k-8::33] = score(pred,rows[:,40])
    np.testing.assert_array_equal(actual[:,1],expected[:,1])
    np.testing.assert_allclose(actual[:,0],expected[:,0],atol=.0001,rtol=.00001)
    return dict(tag=tag, positions=len(x), max_loss_error=float(abs(actual[:,0]-expected[:,0]).max()),
                correctness_mismatches=0)

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {'s': Calibrated()}
        if (ROOT/'assets'/'stories15M.bin').is_file():
            cls.models['l'] = Calibrated('l')

    def test_locks_and_search(self):
        verify()
        for tag in 'sl':
            cfg = json.loads((ROOT/'models'/(tag+'-rank.json')).read_text())
            self.assertEqual(cfg['width'],len(cfg['weights']))
            self.assertEqual(cfg['loss'],min(t['loss'] for t in cfg['search']))
            self.assertTrue(len(cfg['rounds'])==4 or max(cfg['rounds'][-2:])<.001)

    def test_results(self):
        for tag in 'sl':
            with np.load(OUT/(tag+'-scores8.npz')) as z:
                self.assertEqual(summarize(z),json.loads((OUT/(tag+'-summary8.json')).read_text()))

    def test_distinct_contexts(self):
        for tag in 'sl':
            rows = np.concatenate([tokens(tag,g).reshape(-1,41) for g in ('test','fresh8')])
            self.assertEqual(len(np.unique(rows[:,:40],axis=0)),5280)

    def test_all_lengths(self):
        for tag,m in self.models.items():
            rows = tokens(tag,'fresh8')
            with np.load(OUT/(tag+'-scores8.npz')) as z:
                truth = z['v08']
            for k in range(8,41):
                b = rows[:,k-8]
                p = m.forward(b[:,40-k:40])
                self.assertTrue((p>=0).all())
                np.testing.assert_allclose(p.sum(1),1,atol=1e-10)
                np.testing.assert_allclose(score(p,b[:,40]),truth[:,k-8],atol=.0001)

    def test_shortlist_objective(self):
        for tag,m in self.models.items():
            b = tokens(tag,'fresh8')[:,0]
            x,y,k = b[:,32:40],b[:,40],np.full(len(b),8)
            h = m.net.forward(np.column_stack((np.ones(len(b),int),x)))[:,-1]
            ps, cols = router(corrected(m.matrix,h,k)@m.net.emb.T,x,k,m.mem)
            base = combine(ps,cols,m.config)
            ids,p,f = candidates(ps,base,x,k,cols)
            np.testing.assert_array_equal(apply(base,ids,f,[]),base)
            data = (np.log(p),np.log(1-p.sum(1)),np.log(base[np.arange(len(b)),y]),f,
                    ((ids==y[:,None])[:,:,None]*f).sum(1))
            fn = objective(data,len(m.weights),0)
            loss, grad = fn(m.weights)
            self.assertAlmostEqual(loss,score(m.forward(x),y)[:,0].mean(),places=7)
            eps = 1e-5
            numeric = [(fn(m.weights+v)[0]-fn(m.weights-v)[0])/(2*eps)
                       for v in np.eye(len(grad))*eps]
            np.testing.assert_allclose(grad,numeric,atol=1e-7)

    def test_input(self):
        for m in self.models.values():
            for x in [[], [[1]], [[1]*41], [[-1]*8], [[len(m.net.emb)]*8], [[.5]*8]]:
                with self.assertRaises(ValueError):
                    m.forward(x)

if __name__=='__main__':
    if '--full' in sys.argv:
        print(json.dumps([replay(t) for t in 'sl'],indent=2))
    else:
        unittest.main(verbosity=2)
