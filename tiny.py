"""NumPy inference for the specific public stories260K checkpoint. No network or pickle."""
from pathlib import Path
import struct
from hashlib import sha256
import numpy as np
from scipy.special import softmax,expit

ROOT=Path(__file__).resolve().parent/'external'
HASHES={'stories260K.bin':'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696',
        'tok512.bin':'037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312'}


def asset(name):
    data=(ROOT/name).read_bytes()
    if sha256(data).hexdigest()!=HASHES[name]:
        raise ValueError('Unexpected checkpoint or vocabulary')
    return data


class Tiny:
    def __init__(self):
        tok=asset('tok512.bin')
        self.words=[]
        self.scores=[]
        pos=4
        for _ in range(512):
            score,size=struct.unpack_from('<fi',tok,pos)
            self.words.append(tok[pos+8:pos+8+size].decode())
            self.scores.append(score)
            pos+=8+size
        assert pos==len(tok)
        self.ids={s:i for i,s in enumerate(self.words)}
        data=asset('stories260K.bin')
        assert struct.unpack_from('<7i',data)==(64,172,5,8,4,512,512)
        f=np.frombuffer(data,dtype='<f4',offset=28)
        pos=0
        def read(*shape):
            nonlocal pos
            n=int(np.prod(shape))
            pos+=n
            return f[pos-n:pos].reshape(shape)
        self.emb=read(512,64)
        self.an=read(5,64)
        self.q=read(5,64,64)
        self.k=read(5,32,64)
        self.v=read(5,32,64)
        self.o=read(5,64,64)
        self.fn=read(5,64)
        self.w1=read(5,172,64)
        self.w2=read(5,64,172)
        self.w3=read(5,172,64)
        self.norm=read(64)
        self.cos=read(512,4)[:,None,:]
        self.sin=read(512,4)[:,None,:]
        assert pos==f.size
        self.mask=np.triu(np.full((512,512),-np.inf,dtype='f'),1)

    def encode(self,text):
        tokens=[1]
        if text:tokens.append(self.ids[' '])
        for c in text:
            if c in self.ids: tokens.append(self.ids[c])
            else: tokens.extend(3+n for n in c.encode())
        while True:
            best=-np.inf
            index=None
            for j in range(1,len(tokens)-1):
                i=self.ids.get(self.words[tokens[j]]+self.words[tokens[j+1]])
                if i is not None and self.scores[i]>best:
                    best,index,val=self.scores[i],j,i
            if index is None:break
            tokens[index:index+2]=[val]
        return tokens

    def rope(self,q):
        t=q.shape[1]
        a,b=q[...,::2],q[...,1::2]
        x=self.cos[:t]
        y=self.sin[:t]
        return np.stack((x*a-y*b,x*b+y*a),axis=-1).reshape(q.shape)

    def forward(self,ids):
        ids=np.asarray(ids)
        if ids.ndim!=2 or not 0<ids.shape[1]<=512 or ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=512:
            raise ValueError('Invalid token batch')
        n,t=ids.shape
        def rms(x,w):
            return x*(1/np.sqrt((x*x).mean(-1,keepdims=True)+1.e-5))*w
        h=self.emb[ids]
        for i in range(5):
            u=rms(h,self.an[i])
            q=self.rope((u@self.q[i].T).reshape(n,t,8,8)).transpose(0,2,1,3)
            k=self.rope((u@self.k[i].T).reshape(n,t,4,8)).repeat(2,2).transpose(0,2,3,1)
            v=(u@self.v[i].T).reshape(n,t,4,8).repeat(2,2).transpose(0,2,1,3)
            att=softmax((q@k)*np.float32(8**-.5)+self.mask[:t,:t],axis=-1)
            h=h+((att@v).transpose(0,2,1,3).reshape(n,t,64)@self.o[i].T)
            z=rms(h,self.fn[i])
            g=z@self.w1[i].T
            h=h+(g*expit(g)*(z@self.w3[i].T))@self.w2[i].T
        return rms(h,self.norm)

    def features(self,texts):
        seq=[self.encode(t) for t in texts]
        output=np.empty((len(seq),64),dtype=np.float64)
        lengths=np.array(list(map(len,seq)))
        for length in np.unique(lengths):
            ix=np.flatnonzero(lengths==length)
            for start in range(0,len(ix),32):
                rows=ix[start:start+32]
                output[rows]=self.forward([seq[j] for j in rows])[:,-1]
        return output

    def greedy(self,n=200):
        tokens=[1]
        for _ in range(n):
            h=self.forward([tokens])[0,-1]
            nxt=int((self.emb@h).argmax())
            if nxt==1:break
            tokens.append(nxt)
        return b''.join(bytes([k-3]) if 3<=k<259 else self.words[k].encode() for k in tokens[1:]).decode().removeprefix(' ')


if __name__=='__main__':
    net=Tiny()
    s=net.greedy()
    print(len(s),sha256(s.encode()).hexdigest(),repr(s[:52]))
