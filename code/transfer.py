"""Finite-population risk of cross-mixture calibration. No external labels used in fitting."""
import sys
from pathlib import Path
import numpy as np
from itertools import combinations
V=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V/'code_repro'))
import cahm_core as cc
R=V/'results'

def design(y7,f7,f28,t):
    conv=np.maximum(f28,.5)*cc.beta_cc_mc2010(t)
    return np.column_stack((y7-f7,y7/conv-1,f7/conv-1))

def update(f,z,b):
    return f+z[0]*b[0]+f*(z[1]*b[1]+z[2]*b[2])

def moments(z, f, y):
    """Target i cannot be selected. Return MSE0, q, H, V for loss B-2b'q+b'(H+V/k)b."""
    n=len(z)-1
    assert n>=2 and len(f)==len(z)==len(y)
    A=np.column_stack((np.ones_like(f),f,f))
    mu=(z.sum(axis=0)-z)/n
    zz=z.T@z-np.einsum('ni,nj->nij',z,z)
    C=(zz-n*np.einsum('ni,nj->nij',mu,mu))/(n-1)
    x=A*mu
    v=np.mean(A[:,:,None]*C*A[:,None,:],axis=0)
    return float(np.mean((y-f)**2)), x.T@(y-f)/len(y), x.T@x/len(y)-v/n, v

def pairs(age,mix):
    def pool(lo,hi):
        d={}
        for i in np.flatnonzero((age>=lo)&(age<=hi)):
            d.setdefault(mix[i],i)
        return d
    u=pool(6,8);w=pool(25,31)
    ks=sorted(set(u).intersection(w))
    return np.array([u[k] for k in ks],int),np.array([w[k] for k in ks],int)

def fit_transfer(y,age,g,mix,p,p28,k=3):
    stats=[]
    for s in sorted(set(g.tolist())):
        a=np.flatnonzero(g==s)
        u,w=pairs(age[a],mix[a])
        if len(u)<k+3:continue
        e,t=a[u],a[w]
        stats.append(moments(design(y[e],p[e],p28[e],age[e]),p[t],y[t]))
    b0,q,h,v=[np.mean(t,axis=0) for t in zip(*stats)]
    M=h+v/k
    co=np.linalg.pinv(M,rcond=1e-10)@q
    return dict(n=len(stats),k=k,b=co.tolist(),q=q.tolist(),H=h.tolist(),V=v.tolist(),
                min_eig_M=float(np.linalg.eigvalsh(M).min()),B0=b0,
                scalar=float(np.clip(q[1]/M[1,1],0,1)))

def oof_both(X,y,g,seed,key,cols):
    X28=X.copy()
    X28[:,cols.index('age_days')]=28
    X28[:,cols.index('log_age')]=np.log(28.)
    f=np.empty(len(y));f28=np.empty(len(y))
    folds=cc.make_group_folds(g,n_splits=5,key=f'{key}_s{seed}')
    for j,stud in enumerate(folds):
        test=np.isin(g,stud)
        f[test],m=cc.fit_predict_base(X[~test],y[~test],X[test],seed=seed+j+1)
        f28[test]=m.predict(X28[test])
    return f,f28

def score(a,b,k):
    b=np.asarray(b,float)
    base,q,h,v=a
    return float(base-2*b@q+b@(h+v/k)@b)

def audit_moments(z,f,y,b):
    """Compare analytic average with enumeration of each uniformly sampled set."""
    a=moments(z,f,y)
    worst=0.
    for k in range(1,len(y)):
        mse=[]
        for S in combinations(range(len(y)),k):
            test=np.ones(len(y),bool);test[list(S)]=False
            p=update(f[test],z[list(S)].mean(0),b)
            mse.append(np.mean((p-y[test])**2))
        worst=max(worst,abs(score(a,b,k)-np.mean(mse)))
    return worst

def projection(y,f,p):
    d=p-f; r=y-f
    par=(d@f)/(f@f)*f
    perp=d-par
    return np.array([np.mean((y-p)**2),np.mean(2*r*par-par**2),np.mean(2*r*perp-perp**2)])


