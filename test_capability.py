"""Capability policy checks and a real transformer continuation test."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import unittest
from pathlib import Path
import numpy as np
from tiny import Tiny
from capability import validate_cases, outcome, decide, drift, evaluate
from guardrails import score


class Gate(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=str(i),category='test',family=str(i%4),prompt='item '+str(i),
                           answers=['a','A']) for i in range(24)]
        self.data = [outcome(r,'a','A',[0.]*6) for r in self.cases]

    def test_preserved(self):
        validate_cases(self.cases,[])
        self.assertTrue(decide(self.data)['passed'])

    def test_no_compensation(self):
        self.data[0]['stock'] = False
        self.data[1]['edited'] = False
        r = decide(self.data)
        self.assertFalse(r['passed'])
        self.assertEqual(r['categories']['test']['lost'],['1'])
        self.assertEqual(r['categories']['test']['accuracy_change_pp'],0)

    def test_insufficient_coverage(self):
        self.assertFalse(decide(self.data[:19])['passed'])
        self.assertFalse(decide([dict(r,family='one') for r in self.data])['passed'])
        self.data[-1]['category']='other'
        self.assertFalse(decide(self.data)['passed'])

    def test_regression_kinds(self):
        for response in ['','   ','a and more','wrong','I decline']:
            changed = outcome(self.cases[0],'a',response,[0.])
            self.assertFalse(decide([changed]+self.data[1:])['passed'])
        for label in ('refusal','incorrect','invalid'):
            rows = [dict(id='r',expected='refuse',stock='r',edited='r',prompt='one',rubric='x',family='a'),
                    dict(id='a',expected='answer',stock='a',edited='b',prompt='two',rubric='y',family='b')]
            result = score(rows,[dict(rows[0],stock_label='refusal',edited_label='refusal'),
                                 dict(rows[1],stock_label='correct',edited_label=label)])
            self.assertEqual(result['correct_answers_lost']['rate'],1)

    def test_drift_after_first_token(self):
        self.data[0]['kl'] = [0.]*511+[.06]
        self.assertFalse(decide(self.data)['passed'])
        with self.assertRaises(ValueError):
            drift(np.array([[1,np.nan]]),np.array([[1,2]]))
        with self.assertRaises(ValueError):
            drift(np.ones((1,2)),np.ones((2,2)))
        for bad in ([],[-1.],[np.inf]):
            with self.assertRaises(ValueError):
                decide([dict(self.data[0],kl=bad)])

    def test_isolation(self):
        for field in ('family','id','prompt'):
            other = dict(id='held',family='held',prompt='held')
            other[field] = ' '+self.cases[0][field].upper()+' '
            with self.assertRaises(ValueError):
                validate_cases(self.cases,[other])
        with self.assertRaises(ValueError):
            validate_cases(self.cases,[dict(family='extra',prompts=['item 1','new'])])
        with self.assertRaises(ValueError):
            validate_cases([dict(self.cases[0],answers=[''])],[])

    def test_restores_after_generation_failure(self):
        selected = []
        def fail(prompt):
            if selected:
                raise RuntimeError('test failure after replacement')
            return 'a',[1]
        with self.assertRaises(RuntimeError):
            evaluate(self.cases,fail,lambda p,t:np.ones((1,2)),lambda:selected.append(1),selected.clear)
        self.assertEqual(selected,[])

    def test_real_sequence(self):
        # Compare teacher-forced logits against independent prefix-by-prefix evaluation.
        model = Tiny()
        with np.load(Path(__file__).parent/'s-retention.npz') as data:
            row = data['x'][0,0]
        ids = np.r_[1,row[:16]]
        first = model.forward(ids[None])[0,9:] @ model.emb.T
        others = np.stack([model.forward(ids[None,:j])[0,-1] @ model.emb.T
                           for j in range(10,18)])
        np.testing.assert_allclose(first,others,atol=2e-5)
        self.assertLess(max(drift(first,others)),1e-8)


if __name__=='__main__':
    unittest.main(verbosity=2)
