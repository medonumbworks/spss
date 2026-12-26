#!/usr/bin/env python3
"""Physical-bias and serial tests on the 856 Loto 7 draws. Null distributions by simulation of the same statistic (fair draws), fixed seed."""
import numpy as np, pandas as pd, sys, json
from math import comb
rng=np.random.default_rng(20261226); R=int(sys.argv[1]) if len(sys.argv)>1 else 4000
d=pd.read_csv('data/draws.csv'); X=d[[f'n{i}' for i in range(1,8)]].values-1; B=d.bonus.values-1; n=len(d)
def onehot(X): 
    Y=np.zeros((len(X),35),dtype=np.int32); np.put_along_axis(Y,X,1,1); return Y
def stats(Y,B):
    c=Y.sum(0); e=n*7/35; chi=((c-e)**2/(e*(1-7/35))).sum()*34/35                      # corrected for drawing without replacement
    cb=np.bincount(B,minlength=35); chib=((cb-n/35)**2/(n/35)).sum()
    P=(Y.T@Y).astype(float); iu=np.triu_indices(35,1); ep=n*comb(7,2)/comb(35,2); chip=((P[iu]-ep)**2/ep).sum()
    ov=(Y[1:]*Y[:-1]).sum(1); lag=[(Y[k:]*Y[:-k]).sum(1).mean() for k in range(1,11)]
    half=n//2; c1,c2=Y[:half].sum(0),Y[half:].sum(0); r=np.corrcoef(c1,c2)[0,1]
    adj=(np.diff(np.nonzero(Y)[1].reshape(-1,7),axis=1)==1).sum(1).mean(); su=(Y@np.arange(1,36)); 
    return dict(chi=chi,chib=chib,chip=chip,maxc=c.max(),minc=c.min(),ov3=(ov>=3).sum(),ovmean=ov.mean(),ovvar=ov.var(),lagmax=max(lag),lagmin=min(lag),halfcorr=r,adj=adj,summean=su.mean(),sumvar=su.var())
obs=stats(onehot(X),B); keys=list(obs)
sim={k:np.empty(R) for k in keys}
for r in range(R):
    Z=np.argsort(rng.random((n,35)),axis=1)[:,:8]; s=stats(onehot(Z[:,:7]),Z[:,7])
    for k in keys: sim[k][r]=s[k]
print("draws",n,d.date.iloc[0],d.date.iloc[-1],"simulations",R)
for k in keys:
    a=sim[k]; lo=(a<=obs[k]).mean(); hi=(a>=obs[k]).mean(); print(f"{k:9s} observed {obs[k]:9.3f}  fair mean {a.mean():9.3f} sd {a.std():7.3f}  two-sided p = {min(1,2*min(lo,hi)):.4f}")
Y=onehot(X); ov=(Y[1:]*Y[:-1]).sum(1); p3=sum(comb(7,k)*comb(28,7-k) for k in range(3,8))/comb(35,7)
print("overlap with previous draw, histogram",np.bincount(ov,minlength=8).tolist(),"expected",[round((n-1)*comb(7,k)*comb(28,7-k)/comb(35,7),1) for k in range(8)])
from scipy.stats import binom
print(f">=3 shared: {int((ov>=3).sum())} of {n-1}, expected {(n-1)*p3:.1f}, one-sided binomial p = {binom.cdf((ov>=3).sum(),n-1,p3):.2e}")
yr=pd.to_datetime(d.date).dt.year.values[1:]
print("by year: ",{int(y):(int((ov[yr==y]>=3).sum()),int((yr==y).sum()),round(float(p3*(yr==y).sum()),1)) for y in np.unique(yr)})
for k in range(2,13): 
    o=(Y[k:]*Y[:-k]).sum(1); print(f"lag {k}: >=3 shared {int((o>=3).sum())} of {len(o)} expected {len(o)*p3:.1f} p2={min(1,2*min(binom.cdf((o>=3).sum(),len(o),p3),binom.sf((o>=3).sum()-1,len(o),p3))):.3f}")
