#!/usr/bin/env python3
"""Physical-bias and serial tests on all Loto 6/45 draws since 2010; null distributions by simulating the same statistics with fair draws (fixed seed)."""
import numpy as np, pandas as pd, sys
from math import comb
from scipy.stats import binom
seed,R=int(sys.argv[1]),int(sys.argv[2]); since=sys.argv[3]; rng=np.random.default_rng(seed)
d=pd.read_csv('data/draws.csv'); d=d[d.date>=since]; X=d[[f'n{i}' for i in range(1,7)]].values-1; B=d.bonus.values-1; n=len(d)
def onehot(X): Y=np.zeros((len(X),45),np.float32); np.put_along_axis(Y,X,1,1); return Y
iu=np.triu_indices(45,1); ep=n*comb(6,2)/comb(45,2); e=n*6/45
def stats(Y,B):
    c=Y.sum(0); P=Y.T@Y; ov=(Y[1:]*Y[:-1]).sum(1); h=n//2; c1,c2=Y[:h].sum(0),Y[h:].sum(0); nz=np.nonzero(Y)[1].reshape(-1,6); s=nz.sum(1)
    lag=[(Y[k:]*Y[:-k]).sum(1).mean() for k in range(1,11)]
    return dict(numbers_chi2=((c-e)**2/(e*39/45)).sum()*44/45,bonus_chi2=((np.bincount(B,minlength=45)-n/45)**2/(n/45)).sum(),pairs_chi2=((P[iu]-ep)**2/ep).sum(),max_count=c.max(),min_count=c.min(),repeat_mean=ov.mean(),repeat_var=ov.var(),repeat3plus=(ov>=3).sum(),lag_max=max(lag),lag_min=min(lag),half_corr=np.corrcoef(c1,c2)[0,1],neighbours=(np.diff(nz,axis=1)==1).sum(1).mean(),sum_mean=s.mean(),sum_var=s.var())
obs=stats(onehot(X),B); sim={k:[] for k in obs}
for _ in range(R):
    Z=np.argpartition(rng.random((n,45)),7,axis=1)[:,:7]; Z=np.take_along_axis(Z,np.argsort(rng.random((n,7)),1),1)
    for k,v in stats(onehot(Z[:,:6]),Z[:,6]).items(): sim[k].append(v)
print("draws",n,d.date.iloc[0],d.date.iloc[-1],"simulations",R)
for k in obs: a=np.array(sim[k]); lo,hi=(a<=obs[k]).mean(),(a>=obs[k]).mean(); print(f"  {k:13s} observed {obs[k]:9.3f}  fair {a.mean():9.3f} +- {a.std():7.3f}  p = {min(1,2*min(lo,hi)):.3f}")
Y=onehot(X); c=Y.sum(0); o=np.argsort(-c); print("  most drawn",[(int(i+1),int(c[i])) for i in o[:6]],"least",[(int(i+1),int(c[i])) for i in o[-6:]],"expected %.1f"%e)
