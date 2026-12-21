"""Single-pass signed correction with optional token calibration."""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.special import softmax
from tiny import HASHES
ANCHORS=(8,16,32,40)
ROOT=Path(__file__).resolve().parent

def interpolate(values,k):
    if not isinstance(k,(int,np.integer)) or not 8<=k<=40:raise ValueError('Use 8 to 40 content tokens')
    if k in ANCHORS:return values[ANCHORS.index(k)]
    j=np.searchsorted(ANCHORS,k)
    a,b=ANCHORS[j-1:j+1]
    t=np.log(k/a)/np.log(b/a)
    return (1-t)*values[j-1]+t*values[j]

def components(z,raw,prior,edge):
    p=softmax(z,axis=-1)
    entropy=np.logaddexp.reduce(z,axis=-1,keepdims=True)-(z*p).sum(-1,keepdims=True)
    difference=z-raw
    centered=difference-(difference*p).sum(-1,keepdims=True)
    disagreement=np.sqrt((centered**2*p).sum(-1,keepdims=True))
    e=np.clip((entropy-3.)/2.,-1.,1.)
    d=np.clip(disagreement,0,2)
    return [z,prior,edge,e*z,d*z,e*prior,d*prior,e*edge,d*edge,centered,d*centered,e*centered]

@dataclass
class Model:
    matrix:np.ndarray
    offset:np.ndarray
    temp:np.ndarray
    prior:np.ndarray
    edge:np.ndarray
    coef:np.ndarray
    def __post_init__(self):
        for a,shape in zip(self.arrays(),[(4,64,64),(4,64),(4,),(512,),(512,512),(12,)]):
            if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid correction parameters')
    def arrays(self):
        return self.matrix,self.offset,self.temp,self.prior,self.edge,self.coef
    def save(self,path):
        i,j=self.edge.nonzero()
        np.savez_compressed(path,matrix=self.matrix,offset=self.offset,temp=self.temp,prior=self.prior,
            ix=i.astype('int16'),jx=j.astype('int16'),edge=self.edge[i,j],coef=self.coef,
            hashes=list(HASHES.values()),version=6)
    @classmethod
    def load(cls,path=ROOT/'models'/'signed_fixed.npz'):
        with np.load(path,allow_pickle=False) as a:
            if a['hashes'].tolist()!=list(HASHES.values()) or int(a['version'])!=6:raise ValueError('Wrong model or format')
            i,j=a['ix'],a['jx']
            if i.shape!=j.shape or i.shape!=a['edge'].shape or i.ndim!=1 or i.dtype.kind!='i' or j.dtype.kind!='i' or np.any((i<0)|(j<0)|(i>=512)|(j>=512)):
                raise ValueError('Bad transition index')
            edge=np.zeros((512,512))
            edge[i,j]=a['edge']
            return cls(a['matrix'],a['offset'],a['temp'],a['prior'],edge,a['coef'])
    def predict(self,h,k,last,emb):
        x=np.asarray(h,dtype=float)
        last=np.asarray(last)
        if x.ndim!=2 or x.shape[1]!=64 or not np.isfinite(x).all():raise ValueError('Expected finite hidden states')
        if last.shape!=(len(x),) or last.dtype.kind not in 'ui' or ((last<0)|(last>=512)).any():raise ValueError('Bad last tokens')
        u=x@interpolate(self.matrix,k)+interpolate(self.offset,k)
        z=u@emb.T
        if not self.coef[3:].any():
            return self.coef[0]*z+self.coef[1]*self.prior+self.coef[2]*self.edge[last]
        raw=(x@emb.T)*interpolate(self.temp,k)
        cols=components(z,raw,self.prior,self.edge[last])
        return sum(a*b for a,b in zip(self.coef,cols))
    def forward(self,net,ids):
        ids=np.asarray(ids)
        if ids.ndim!=2 or not len(ids) or not 9<=ids.shape[1]<=41 or not (ids[:,0]==1).all():
            raise ValueError('Supply BOS then 8 to 40 content tokens per row')
        return self.predict(net.forward(ids)[:,-1],ids.shape[1]-1,ids[:,-1],net.emb)
