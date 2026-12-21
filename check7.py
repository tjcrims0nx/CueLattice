"""Offline integration checks and independent model arithmetic, no synthetic benchmark inputs."""
from data7 import *
from cuelattice import CueLattice,signals
from neural7 import OUT
from evaluate7 import score
import unittest
def independent(net,seq):
    """Double precision evaluation with complex rotary positions and explicit head loops."""
    h=net.emb[seq].astype(float)
    n=len(seq)
    layers,dim=net.an.shape
    heads=6 if dim==288 else 8
    width=dim//heads
    rotation=np.exp(1j*np.outer(np.arange(n),10000.**(-np.arange(0,width,2)/width)))
    def rotate(x):
        xx=x.reshape(n,-1,width)
        return (xx[:,:,::2]+1j*xx[:,:,1::2])*rotation[:,None]
    def norm(x,w):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5)*w
    for i in range(layers):
        u=norm(h,net.an[i])
        q=rotate(u@net.q[i].T)
        k=rotate(u@net.k[i].T)
        v=(u@net.v[i].T).reshape(n,-1,width)
        blocks=[]
        for j in range(heads):
            g=j*k.shape[1]//heads
            a=(q[:,j]@k[:,g].conj().T).real/np.sqrt(width)
            a[np.triu_indices(n,1)]=-np.inf
            a=np.exp(a-a.max(1,keepdims=True))
            blocks.append((a/a.sum(1,keepdims=True))@v[:,g])
        h+=np.column_stack(blocks)@net.o[i].T
        u=norm(h,net.fn[i])
        g=u@net.w1[i].T
        h+=((u@net.w3[i].T)*g/(1+np.exp(-g)))@net.w2[i].T
    return norm(h,net.norm)

class TestCueLattice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models={'s':CueLattice('s')}
        if (ROOT/'assets'/'stories15M.bin').exists() and (ROOT/'assets'/'tokenizer.bin').exists():
            cls.models['l']=CueLattice('l')
        print('Model checks on',list(cls.models))
    def test_manifest(self):
        self.assertEqual(len({b['hash'] for b in FIT+DEV+SELECT+TEST}),36)
    def test_parameters(self):
        for line in (ROOT/'locked.sha256').read_text().splitlines():
            sha,name=line.split()
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),sha)
    def test_independent_transformer(self):
        for t,m in self.models.items():
            for k in (8,23,40):
                x=tokens(t,'test')[0,k-8,40-k:40]
                seq=np.r_[1,x]
                ref=independent(m.net,seq)
                np.testing.assert_allclose(m.net.forward(seq[None])[0],ref,atol=.002,rtol=.002)
                self.assertEqual(np.argmax(ref[-1]@m.net.emb.T),np.argmax(m.net.forward(seq[None])[0,-1]@m.net.emb.T))
    def test_replay_all_lengths(self):
        for t,m in self.models.items():
            with np.load(OUT/(t+'-scores.npz')) as z:
                rows=tokens(t,'test')
                for k in range(8,41):
                    b=rows[:,k-8]
                    p=m.forward(b[:,40-k:40])
                    np.testing.assert_allclose(p.sum(1),1,atol=1e-8)
                    self.assertTrue((p>=0).all())
                    np.testing.assert_allclose(score(p,b[:,40]),z['CueLattice'][:,k-8],atol=1e-4)
    def test_batch(self):
        for t,m in self.models.items():
            a=tokens(t,'test')[:,4,28:40]
            np.testing.assert_allclose(m.forward(a[:1])[0],m.forward(a)[0],atol=.00002)
    def test_invalid(self):
        for t,m in self.models.items():
            for x in [[],[[1]],[[0]*41],[[-1]*12],[[len(m.net.emb)]*8],[[.125]*18]]:
                with self.assertRaises(ValueError):m.forward(x)
    def test_support_is_causal(self):
        for t,m in self.models.items():
            a=tokens(t,'test')[:,0,:40]
            p,log=m.mem.distributions(a,np.full(len(a),8))
            q,log2=m.mem.distributions(a[:,-8:],np.full(len(a),8))
            np.testing.assert_array_equal(log,log2)
            for u,v in zip(p,q):
                np.testing.assert_array_equal(u,v)
                np.testing.assert_allclose(u.sum(1),1,atol=1e-5)
    def test_summary(self):
        for t in ['s','l']:
            d=json.loads((OUT/(t+'-summary.json')).read_text())
            with np.load(OUT/(t+'-scores.npz')) as a:
                for name in d:
                    self.assertEqual(a[name].shape,(8,330,2))
                    np.testing.assert_allclose(a[name].mean((0,1)),[d[name]['nll'],d[name]['accuracy']])
    def test_stopping_rule(self):
        for tag in 'sl':
            for model in ['direct','temperature','signed']:
                d=json.loads((OUT/(tag+'-'+model+'-best.json')).read_text())
                self.assertEqual(d['loss'],min(row[1] for row in d['candidates']))
                self.assertTrue(all(0<=r['gain']<.001 for r in d['trail'][-2:]))
if __name__=='__main__':unittest.main(verbosity=2)
