"""CueLattice | Rank next-token candidates for a real passage supplied by the caller."""
from cuelattice import CueLattice
import argparse
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('text')
    p.add_argument('--model',choices=['260K','15M'],default='260K')
    p.add_argument('--length',type=int)
    a=p.parse_args()
    m=CueLattice('s' if a.model=='260K' else 'l')
    ids=m.net.encode(a.text)[1:]
    n=min(40,len(ids)) if a.length is None else a.length
    if not 8<=n<=min(40,len(ids)):p.error('Supply a longer passage or choose a length from 8 to 40')
    prob=m.forward([ids[-n:]])[0]
    print('CueLattice',a.model,n,'content tokens')
    for idx in prob.argsort()[-5:][::-1]:print(int(idx),repr(m.net.words[idx]),float(prob[idx]))
