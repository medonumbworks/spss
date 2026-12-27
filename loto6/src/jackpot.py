#!/usr/bin/env python3
"""Reconstruct the jackpot pool (tier 6) and the 5+1 pool from the units u and the published wins."""
import sys; sys.path.insert(0,'src'); from crowdfit import *
d,D,W,u=load(); d['u']=u; dates=d.date.tolist()
print("jackpot wins:"); prev=None
for i in np.flatnonzero(d.w6>0):
    s="" if prev is None else f"draws since last win {i-prev}, sum of u {u[prev+1:i+1].sum():.1f}, jackpot / sum = {d.w6[i]*d.p6[i]/u[prev+1:i+1].sum():.4f}"
    print("  ",dates[i],int(d.w6[i]),"x",d.p6[i],s); prev=i
print("draws after the last jackpot win",len(d)-1-prev,"accumulated 4u = %.0f EUR"%(4*u[prev+1:].sum()))
print("5+1 wins:"); prev=None; w=d['w5+1'].values; p=d['p5+1'].values
for i in np.flatnonzero(w>0):
    pool=w[i]*p[i]; acc=None if prev is None else u[prev+1:i+1].sum(); print("  ",dates[i],int(w[i]),"x",p[i],f"pool {pool:.2f}",("" if acc is None else f"accumulated 1u {acc:.2f}  difference to max(7000, acc) {pool-max(7000,acc):.2f}")); prev=i
print("accumulated since the last 5+1 win: %.0f in %d draws"%(u[prev+1:].sum(),len(d)-1-prev))
print("number of winners of tier 6 per draw:",np.bincount(d.w6).tolist(),"tier 5+1:",np.bincount(d['w5+1']).tolist())
