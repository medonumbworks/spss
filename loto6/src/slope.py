#!/usr/bin/env python3
"""Calibration slopes per tier from held-out predictions (mean of the four best crowd models): W_k ~ NB(mean = a * base * (mu/base)^b).  b=1: model right, b<1: model exaggerates popularity differences."""
import sys; sys.path.insert(0,'src'); from crowdfit import *; from scipy.optimize import minimize
d,D,W,u=load(); G=[('results/cv4.jsonl','pairs+low31',.2,.1,.6),('results/cv3.jsonl','pairs+low31',.1,.05,.35),('results/cv4.jsonl','pairs+low31+grid11',.1,.05,.35),('results/cv4.jsonl','pairs+low31+run3',.15,.07,.45)]; mus=[]
from boot import repeats
for f,n,t,b,e in G:
    m=np.zeros((len(u),3))
    for l in open(f):
        r=json.loads(l)
        if (r['name'],r['tau'],r['taub'],r['eps'])==(n,t,b,e): m[r['idx']]=r['mu']
    assert (m>0).all(); mus.append(m)
rp=repeats(d,D)-.8; mu=np.exp(np.mean(np.log(mus),0))*np.exp(np.array([-.0197,-.0314,-.040])*rp[:,None]); base=177.8*u[:,None]*P0
def fit(k,ix): 
    f=lambda p: -nbll(W[ix,k],np.exp(p[0])*base[ix,k]*(mu[ix,k]/base[ix,k])**p[1],np.array(p[2])).sum(); return minimize(f,[0,1,[-6,-4,-2.5][k]],method='Nelder-Mead',options=dict(maxiter=2000,xatol=1e-5,fatol=1e-5)).x
rng=np.random.default_rng(3); n=len(u)
for k,t in enumerate(('3','4','5 incl. 5+1')):
    p=fit(k,np.arange(n)); B=np.array([fit(k,rng.integers(0,n,n)) for _ in range(120)]); print(f"tier {t}: level a {np.exp(p[0]):.3f}  slope b {p[1]:.3f} (bootstrap sd {B[:,1].std():.3f})  dispersion alpha {np.exp(p[2]):.4f};  spread of log(mu/base) sd {np.log(mu[:,k]/base[:,k]).std():.3f}")
# tier 6: 6 winners in 309 draws; observed/expected
