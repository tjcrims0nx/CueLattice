"""Backoff estimates over the fit books only. Store sparse continuation counts."""
from data7 import np,CACHE
def build(tag):
    with np.load(CACHE/(tag+'-streams.npz')) as f:
        streams=[f[k].astype('int64') for k in f.files]
    vocab=512 if tag=='s' else 32000
    unigram=np.bincount(np.concatenate(streams),minlength=vocab)
    db={'unigram':unigram}
    for n in (1,2,3):
        joint=[]
        for tokens in streams:
            packed=tokens[n:].copy()
            for i in range(1,n+1):packed|=tokens[n-i:len(tokens)-i]<<(15*i)
            joint.append(packed)
        ids,count=np.unique(np.concatenate(joint),return_counts=True)
        db['id'+str(n)]=ids
        db['c'+str(n)]=count.astype('i4')
    np.savez_compressed(CACHE/(tag+'-counts.npz'),**db)

class Memory:
    def __init__(self,tag):
        with np.load(CACHE/(tag+'-counts.npz')) as f:
            u=f['unigram']+.1
            self.base=(u/u.sum()).astype('f')
            self.tables=[(f['id'+str(k)],f['c'+str(k)]) for k in (1,2,3)]
    def distributions(self,x,k,discount=.75):
        """Returns uni- through four-gram probabilities, cache and log support."""
        n=len(x)
        m=len(self.base)
        p=np.broadcast_to(self.base,(n,m)).copy()
        out=[p]
        logs=[]
        for j,(ids,c) in enumerate(self.tables,1):
            keys=np.zeros(n,dtype='int64')
            for a in range(-j,0):keys=(keys<<15)+x[:,a]
            left=np.searchsorted(ids,keys<<15)
            right=np.searchsorted(ids,(keys+1)<<15)
            p=p.copy()
            support=[]
            for row,(l,r) in enumerate(zip(left,right)):
                total=c[l:r].sum()
                support.append(total)
                if total:
                    p[row]*=discount*(r-l)/total
                    p[row,ids[l:r]&32767]+=(c[l:r]-discount)/total
            logs.append(np.log1p(support))
            out.append(p)
        local=np.zeros_like(p)
        for row,num in enumerate(k):
            np.add.at(local[row],x[row,-num:],1./num)
        return out+[local],np.stack(logs,axis=1)
if __name__=='__main__':
    for tag in ('s','l'):build(tag)
