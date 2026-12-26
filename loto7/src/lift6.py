#!/usr/bin/env python3
"""Does any number-picking method raise the chance of a SIX (tier 3)?  Walk-forward on draws 301..856, every method sees only earlier draws.
For each draw all tickets are ranked by the method's score; the 196 tickets that had exactly 6 hits are located in that ranking.
Chance level: mean position 0.5; share of the sixes inside the best-ranked 1 % / 10 % of all tickets = 1 % / 10 %.
Null distribution: the same scores against random fair draws (40 replicates), valid because the scores use only earlier draws."""
import csv, sys, json, numpy as np, re
src=open('src/predictors.py').read().split("R=methods(X)")[0].replace("return out","return S"); exec(src)      # same methods, but return the score tables
n=len(X); S=methods(X); last=np.zeros((n,35)); last[1:]=X[:-1]; S['avoid_last_draw']=-last
rng=np.random.default_rng(6); K=60000; smp=np.argsort(rng.random((K,35)),1)[:,:7]; Q=np.zeros((K,35),np.float32); np.put_along_axis(Q,smp,1,1)
def pos(ref,s,D):
    """D: draws as index arrays [m,7]; mean position of the 196 six-hit tickets and their share in the top 1 % and 10 %"""
    m=len(D); inn=np.zeros((m,35),bool); np.put_along_axis(inn,D,True,1); sd=s[D]; tot=sd.sum(1); out=np.argsort(inn,1,kind='stable')[:,:28]      # 28 numbers not drawn
    v=(tot[:,None,None]-sd[:,:,None]+s[out][:,None,:]).reshape(m,-1); lo=np.searchsorted(ref,v-1e-9,'left')/len(ref); hi=np.searchsorted(ref,v+1e-9,'right')/len(ref); p=(lo+hi)/2; w=np.maximum(hi-lo,1e-12)
    sh=lambda q: np.clip((hi-(1-q))/w,0,1).mean(1)      # ties split evenly
    return p.mean(1),sh(.01),sh(.10)
A=np.nonzero(X)[1].reshape(n,7); REP=40
def one(k):
    s=S[k]; rng=np.random.default_rng(sum(map(ord,k)))
    ob=np.zeros((n-START,3)); nu=np.zeros((n-START,REP,3))
    R=Q@s[START:].T.astype(np.float32); R=np.sort(R,0)
    for t in range(START,n):
        ref=R[:,t-START].astype(float); D=np.vstack([A[t][None],np.argsort(rng.random((REP,35)),1)[:,:7]]); a=np.stack(pos(ref,s[t],D),1); ob[t-START]=a[0]; nu[t-START]=a[1:]
    o=ob.mean(0); z=nu.mean(0); return k,dict(position=o[0],z_position=(o[0]-z[:,0].mean())/z[:,0].std(),lift_top1=o[1]/.01,se_top1=z[:,1].std()/.01,lift_top10=o[2]/.1,se_top10=z[:,2].std()/.1)
from multiprocessing import Pool
with Pool(3) as p: res=dict(p.map(one,list(S),chunksize=1))
print(f"test draws {n-START}; each has 196 tickets with exactly 6 hits. lift = share of the sixes in the method's best 1 % (10 %) of tickets / chance")
for k,r in sorted(res.items(),key=lambda x:-x[1]['z_position']): print(f"  {k:16s} mean position {r['position']:.4f} (chance 0.5)  z {r['z_position']:+.2f}   lift best 1 %: {r['lift_top1']:.2f} +- {r['se_top1']:.2f}   best 10 %: {r['lift_top10']:.2f} +- {r['se_top10']:.2f}")
json.dump({k:{a:float(b) for a,b in r.items()} for k,r in res.items()},open('results/plus4/lift6.json','w'),indent=0)
