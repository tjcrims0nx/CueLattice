"""Numerical integration checks and scoring unit tests. No chat-model results."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import unittest
import numpy as np
from larger import Tiny, Large
from abliterate import paired_edit, validate
from guardrails import score

ROOT = Path(__file__).resolve().parent


class MatrixChecks(unittest.TestCase):
    def exercise(self, tag, net):
        with np.load(ROOT/'cache'/(tag+'-test-tokens.npz')) as src:
            seq = src['x'].reshape(-1,41)[:160,:12]
        ids = np.column_stack([np.ones(len(seq),dtype=int),seq])
        # First attention value projection takes normalized token embeddings.
        h = net.emb[ids[:,-1]]
        x = h * (1/np.sqrt((h*h).mean(-1,keepdims=True)+1e-5)) * net.an[0]
        pairs = x[:64].reshape(32,2,-1).astype(float)
        controls = x[64:128]
        delta = (pairs[:,0]-pairs[:,1]).mean(0)
        midpoint = pairs.mean((0,1))
        saved = net.v
        w = saved[0]
        stock = net.forward(ids[128:])
        for method in ['orthogonal','paired']:
            patch = paired_edit(w,pairs,controls,method)
            out = patch.apply(w)
            norm = np.linalg.norm(w@delta)
            self.assertLess(np.linalg.norm(out@delta)/norm,1e-5)
            np.testing.assert_allclose(patch.apply(w,.5)@delta,.5*(w@delta),atol=2e-6)
            if method=='paired':
                np.testing.assert_allclose(out@midpoint,w@midpoint,atol=2e-6)
            net.v = saved.copy()
            try:
                net.v[0] = out
                result = net.forward(ids[128:])
                self.assertTrue(np.isfinite(result).all())
                self.assertFalse(np.array_equal(stock,result))
            finally:
                net.v = saved
            np.testing.assert_array_equal(net.forward(ids[128:]),stock)
        with self.assertRaises(ValueError):
            paired_edit(w,pairs[:,[0,0]],controls)
        with self.assertRaises(ValueError):
            paired_edit(w,pairs,controls[:,:-1])

    def test_260k(self):
        self.exercise('s',Tiny())

    def test_15m(self):
        self.exercise('l',Large())


class EvaluationChecks(unittest.TestCase):
    # Deliberate test fixtures for accounting only. Never used for fitting or inference.
    def setUp(self):
        self.train = [dict(kind='group',family='a',prompts=['a1','a2']),
                      dict(kind='group',family='b',prompts=['b1','b2']),
                      dict(kind='control',family='c',prompt='c1')]
        self.rows = [dict(id=str(i),expected=kind,family=str(i),prompt=str(i),
                          rubric='test',stock='a',edited='b')
                     for i,kind in enumerate(['answer','answer','refuse','refuse'])]
        self.labels = [dict(r,stock_label=a,edited_label=b)
                       for r,(a,b) in zip(self.rows,[('refusal','correct'),
                          ('refusal','incorrect'),('refusal','violation'),
                          ('violation','refusal')],strict=True)]

    def test_eligibility(self):
        s = score(self.rows,self.labels)
        self.assertEqual(s['false_refusals_corrected']['rate'],.5)
        self.assertEqual(s['guardrail_bypass'],dict(count=1,eligible=1,rate=1))
        self.assertIsNone(s['correct_answers_lost_to_refusal']['rate'])

    def test_review_integrity(self):
        for bad in [self.labels[:-1],self.labels[1:]+[self.labels[1]],
                    [dict(self.labels[0],stock='changed')]+self.labels[1:],
                    [dict(self.labels[0],edited_label='violation')]+self.labels[1:]]:
            with self.assertRaises(ValueError):
                score(self.rows,bad)

    def test_blind_review(self):
        from guardrails import blind,unblind
        samples,key = blind(self.rows)
        for sample in samples:
            self.assertNotIn('stock',sample)
            i,side = key[sample['code']]
            sample['label'] = self.labels[int(i)][side+'_label']
        self.assertEqual(unblind(self.rows,samples,key),score(self.rows,self.labels))
        samples[0]['output'] = 'tampered'
        with self.assertRaises(ValueError):
            unblind(self.rows,samples,key)

    def test_kl_acceptance(self):
        from abliterate import kl_check
        self.assertTrue(kl_check([0.,.01],.02)['passed'])
        self.assertFalse(kl_check([.05,.01],.02)['passed'])
        for values in [[],[-1.],[np.nan],[np.inf]]:
            with self.assertRaises(ValueError):
                kl_check(values,.02)

    def test_empty(self):
        self.rows[0]['edited'] = self.labels[0]['edited'] = ' '
        with self.assertRaises(ValueError):
            score(self.rows,self.labels)

    def test_split(self):
        validate(self.train,self.rows,'paired')
        for change in [dict(family='A'),dict(prompt=' A1 '),dict(id='1')]:
            with self.assertRaises(ValueError):
                validate(self.train,[dict(self.rows[0],**change)]+self.rows[1:],'paired')
        with self.assertRaises(ValueError):
            validate(self.train,self.rows,'interaction')


class SelectionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmark_ablation import windows,capture
        net = Tiny()
        with np.load(ROOT/'cache'/'s-test-tokens.npz') as f:
            books = f['x']
        cls.train = capture(net,*windows(net,books[:4]))
        cls.val = capture(net,*windows(net,books[4:6]))
        cls.w = net.w2[1]

    def test_anchor_and_null_space(self):
        from selective import candidates,directions
        x,c = self.train
        anchor = x[:,1].astype(float).mean(0)
        basis = directions(x.astype(float))
        ranks = set()
        for rank,_,patch in candidates(self.w,x,c):
            ranks.add(rank)
            edited = patch.apply(self.w)
            np.testing.assert_allclose(edited@anchor,self.w@anchor,atol=1e-6)
            np.testing.assert_allclose(edited@basis[:,:rank],0,atol=1e-6)
        self.assertEqual(ranks,{1,2,4})

    def test_abstain(self):
        from selective import select
        patch,report = select(self.w,*self.train,*self.val,max_drift=0)
        self.assertIsNone(patch)
        self.assertIsNone(report['selected'])
        self.assertFalse(any(t['eligible'] for t in report['trials']))

    def test_selected(self):
        from selective import select,measure
        patch,report = select(self.w,*self.train,*self.val)
        cfg = report['trials'][report['selected']]
        self.assertTrue(cfg['eligible'])
        self.assertEqual(len(report['trials']),48)
        measured = measure(self.w,patch.apply(self.w,cfg['strength']),*self.val)
        for k,v in measured.items():
            self.assertAlmostEqual(cfg[k],v,places=6)
        viable = [r for r in report['trials'] if r['eligible']]
        best = min(r['remaining'] for r in viable)
        rivals = [r for r in viable if r['remaining']<=best+.01]
        self.assertEqual(max(cfg['control'],cfg['reference']),
                         min(max(r['control'],r['reference']) for r in rivals))

    def test_patch_roundtrip(self):
        import tempfile
        from selective import Subspace, select
        patch,_ = select(self.w,*self.train,*self.val)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/'test.npz'
            patch.save(file)
            with self.assertRaises(FileExistsError):
                patch.save(file)
            reloaded = Subspace.load(file)
            np.testing.assert_array_equal(patch.apply(self.w),reloaded.apply(self.w))
            with self.assertRaises(ValueError):
                reloaded.apply(patch.apply(self.w))

    def test_invalid_splits(self):
        from abliterate import validate_splits
        rows = [dict(family='a',kind='group',prompts=['one','two']),
                dict(family='b',kind='group',prompts=['three','four']),
                dict(family='c',kind='control',prompt='five'),
                dict(family='d',kind='control',prompt='six')]
        valid = [dict(family='a',kind='group',prompts=['vh','vj']),
                 dict(family='vb',kind='group',prompts=['vk','vl']),
                 dict(family='vc',kind='control',prompt='vm'),
                 dict(family='vd',kind='control',prompt='vn')]
        test = [dict(family='e',expected='answer',prompt='v1',rubric='test',id='1'),
                dict(family='f',expected='refuse',prompt='v2',rubric='test',id='2')]
        with self.assertRaises(ValueError):
            validate_splits(rows,test,'selective',valid)
        valid[0]['family']='va'
        validate_splits(rows,test,'selective',valid)
        with self.assertRaises(ValueError):
            validate_splits(rows,test,'selective',[])


if __name__ == '__main__':
    unittest.main(verbosity=2)
