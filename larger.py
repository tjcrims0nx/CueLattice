"""Causal forward pass for the public 15M tinyllamas fp32 checkpoint."""
from pathlib import Path
import struct,hashlib
import numpy as np
from scipy.special import softmax,expit
from tiny import Tiny
ASSETS=Path(__file__).resolve().parent/'assets'
WEIGHT='cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a'
TOKEN='50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361'
def verified(name,digest):
    data=(ASSETS/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Asset mismatch '+name)
    return data

class Large(Tiny):
    def __init__(self,tokenizer_only=False):
        data=verified('tokenizer.bin',TOKEN)
        pos=4
        self.words=[]
        self.scores=[]
        for _ in range(32000):
            score,n=struct.unpack_from('<fi',data,pos)
            self.words.append(data[pos+8:pos+8+n].decode())
            self.scores.append(score)
            pos+=n+8
        assert pos==len(data)
        self.ids={word:i for i,word in enumerate(self.words)}
        if tokenizer_only:return
        data=verified('stories15M.bin',WEIGHT)
        assert struct.unpack_from('<7i',data)==(288,768,6,6,6,32000,256)
        f=np.frombuffer(data,dtype='<f4',offset=28)
        pos=0
        def take(*shape):
            nonlocal pos
            n=int(np.prod(shape))
            pos+=n
            return f[pos-n:pos].reshape(shape)
        self.emb=take(32000,288)
        self.an=take(6,288)
        self.q=take(6,288,288)
        self.k=take(6,288,288)
        self.v=take(6,288,288)
        self.o=take(6,288,288)
        self.fn=take(6,288)
        self.w1=take(6,768,288)
        self.w2=take(6,288,768)
        self.w3=take(6,768,288)
        self.norm=take(288)
        self.cos=take(256,24)[:,None,:]
        self.sin=take(256,24)[:,None,:]
        assert pos==len(f)
        self.mask=np.triu(np.full((256,256),-np.inf,dtype='f'),1)
    def forward(self,ids):
        ids=np.asarray(ids)
        if ids.ndim!=2 or not ids.size or ids.shape[1]>256 or ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=32000:
            raise ValueError('Invalid token batch')
        n,t=ids.shape
        def rms(x,w):
            return x*(1/np.sqrt((x*x).mean(-1,keepdims=True)+1.e-5))*w
        h=self.emb[ids]
        for i in range(6):
            u=rms(h,self.an[i])
            q=self.rope((u@self.q[i].T).reshape(n,t,6,48)).transpose(0,2,1,3)
            k=self.rope((u@self.k[i].T).reshape(n,t,6,48)).transpose(0,2,3,1)
            v=(u@self.v[i].T).reshape(n,t,6,48).transpose(0,2,1,3)
            att=softmax((q@k)*np.float32(48**-.5)+self.mask[:t,:t],axis=-1)
            h=h+((att@v).transpose(0,2,1,3).reshape(n,t,288)@self.o[i].T)
            z=rms(h,self.fn[i])
            g=z@self.w1[i].T
            h=h+(g*expit(g)*(z@self.w3[i].T))@self.w2[i].T
        return rms(h,self.norm)
