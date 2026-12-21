import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import chain
import numpy as np,json,hashlib,urllib.request,base64,sys
from larger import Tiny,Large
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
CACHE.mkdir(exist_ok=True)
def load(path):return json.loads((ROOT/path).read_text())
FIT=load('books.json')+load('prior.json')
DEV=load('fresh.json')
SELECT=load('final.json')
TEST=load('holdout.json')
LENGTHS=[8,16,32,40]
assert len(set(i['hash'] for i in FIT+DEV+SELECT+TEST))==36
def words(b):
    path=ROOT/'corpus'/b['path']
    if not path.is_file():
        path.parent.mkdir(exist_ok=True)
        raw=base64.b64decode(json.load(urllib.request.urlopen('https://api.github.com/repos/'+b['repo']+'/git/blobs/'+b['blob'],timeout=40))['content'])
        if hashlib.sha256(raw).hexdigest()!=b['hash']:raise ValueError('Source hash mismatch')
        path.write_bytes(raw)
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=b['hash']:raise ValueError('Source hash mismatch')
    text=raw.decode('utf-8-sig')
    if path.stem=='1448':
        body=text.split('CHAPTER I. UP THE MOUNTAIN TO ALM-UNCLE')[-1].split('End of The Project Gutenberg Etext of Heidi')[0]
    else:body=text.split('*** START OF THIS PROJECT GUTENBERG EBOOK ')[1].split('\n',1)[1].split('*** END OF THIS PROJECT GUTENBERG EBOOK')[0]
    return body.split()[600:-120]

def encode(tag,b):
    model=Tiny() if tag=='s' else Large(True)
    assert not any(' ' in w[1:] and w.strip() for w in model.words)
    @lru_cache(maxsize=100000)
    def token(w):return model.encode(w)[1:]
    seq=words(b)
    enc=[token(w) for w in seq]
    assert list(chain.from_iterable(enc[:55]))==model.encode(' '.join(seq[:55]))[1:]
    stream=np.array(list(chain.from_iterable(enc)),dtype=np.int32)
    idx=np.arange(len(enc)//48)
    np.random.default_rng(71961+int(Path(b['path']).stem)).shuffle(idx)
    n=96 if b in FIT else 330
    blocks=np.array([list(chain.from_iterable(enc[48*i:48*i+48]))[:41] for i in idx[:n]],dtype=np.int32)
    assert blocks.shape==(n,41)
    return stream,blocks
def build_inputs(tag):
    for group,books in [('fit',FIT),('dev',DEV),('select',SELECT),('test',TEST)]:
        groups=[encode(tag,b) for b in books]
        if group=='fit':np.savez_compressed(CACHE/(tag+'-streams.npz'),*[g[0] for g in groups])
        x=np.stack([g[1] for g in groups])
        np.savez_compressed(CACHE/(tag+'-'+group+'-tokens.npz'),x=x)
        print(tag,group,x.shape,flush=True)
    a=np.concatenate([tokens(tag,key).reshape(-1,41) for key in ['fit','dev','select','test']])
    assert len(np.unique(a[:,:40],axis=0))==len(a)
def tokens(tag,group):
    with np.load(CACHE/(tag+'-'+group+'-tokens.npz'),allow_pickle=False) as f:return f['x']
def contexts(x,k):return np.column_stack((np.ones(len(x),int),x[:,40-k:40]))
def forward(net,x,k):
    return np.concatenate([net.forward(contexts(x[i:i+32],k))[:,-1] for i in range(0,len(x),32)])
def states(arg):
    tag,group=arg
    net=Tiny() if tag=='s' else Large()
    rows=tokens(tag,group).reshape(-1,41)
    if group=='fit':h=np.stack([forward(net,rows,k) for k in LENGTHS],1)
    else:
        h=np.empty((len(rows),net.emb.shape[1]),dtype='f')
        for k in range(8,41):
            h[k-8::33]=forward(net,rows[k-8::33],k)
    np.save(CACHE/(tag+'-'+group+'.npy'),h)
    print(tag,group,h.shape,flush=True)
if __name__=='__main__':
    if '--inputs' in sys.argv:
        with ProcessPoolExecutor(2) as pool:list(pool.map(build_inputs,['s','l']))
    if '--forward' in sys.argv:
        with ProcessPoolExecutor(3) as pool:list(pool.map(states,[(t,g) for t in ('s','l') for g in ('fit','dev','select','test')]))
