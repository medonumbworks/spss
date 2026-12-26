#!/usr/bin/env python3
"""Test: J_t = min(2M, max(1M, sum 36u)); 6+1 pool_t = max(50000, carry+10u_t) + overflow_t, carry includes earlier overflow."""
import pandas as pd, numpy as np, sys
d=pd.read_csv('data/pools.csv')
def simulate(d, j0, c0, start):
    J=j0; C=c0; out=[]
    for _,r in d[d.date>start].iterrows():
        u=r.u
        if u!=u: out.append((r.date,None,None)); J=None; continue
        Jn=J+36*u; over=max(0,Jn-2e6) if J is not None else 0
        J=min(2e6,Jn); pool61=max(5e4,C+10*u)+over; jack=max(1e6,J)
        out.append((r.date,int(r['round']),jack,pool61,r['w7']*r['p7'],r['w6+1']*r['p6+1'],int(r['w6+1'])))
        C=C+10*u+over
        if r['w6+1']>0: C=0.0
        if r['w7']>0: J=0.0
    return out,J,C
# start right after the jackpot win of 2025-10-29; carry of the 6+1 fund then = 10u from 2025-10-18 + overflow of the 3 capped draws
pre=d[(d.date>'2025-10-18')&(d.date<='2025-10-29')]; c0=(10*pre.u+36*pre.u).sum()
out,J,C=simulate(d,0.0,c0,'2025-10-29')
print("date round | predicted pool | paid pool | difference")
for o in out:
    if o[1] is None: print(o); continue
    if o[4]>0: print(o[0],o[1],"JACKPOT",round(o[2],2),round(o[4],2),round(o[2]-o[4],2))
    if o[6]>0: print(o[0],o[1],"6+1 x",o[6],round(o[3],2),round(o[5],2),round(o[3]-o[5],2))
print("after last draw: jackpot fund accumulated",round(J,2),"-> guaranteed jackpot",max(1e6,J)," 6+1 carry",round(C,2))
