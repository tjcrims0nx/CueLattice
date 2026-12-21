"""Predict three paired changes, then mix them in logit space. No inference-time quartet."""
import numpy as np
CUES=np.array([[-1.,-1.,1.],[-1.,1.,-1.],[1.,-1.,-1.],[1.,1.,1.]])

def paired_maps(h,i,ridge):
    n,_,d=h.shape
    c=np.einsum('nkd,ka->nad',h,CUES)/4
    # At unit weights, sum of the flipped terms equals the displacement to 40.
    # Unflipped terms point toward zero contrast.
    targets=c*np.where(CUES[i]<0,2.,-1.)[None,:,None]
    mu=h[:,i].mean(0)
    x=h[:,i]-mu
    cov=x.T@x
    w=np.linalg.solve(cov+np.eye(d)*ridge*np.trace(cov)/d,x.T@targets.reshape(n,-1))
    b=targets.mean(0)- (mu@w).reshape(3,d)
    return w.reshape(d,3,d).transpose(1,0,2),b

