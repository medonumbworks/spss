#!/usr/bin/env python3
"""4 extra tickets for tier 3 (exactly 6 hits, no bonus) next to the 28 played.  Every allowed ticket is examined.
P(tier 3) is the same for every ticket (5,292 of 188,286,560 outcomes) and adds up exactly when no two tickets share more than 4 numbers.
So: maximise the expected net amount of a tier 3 win (sum over the 4 tickets) for overlap limits 2, 3 and 4; exact branch and bound."""
import sys, json, numpy as np
from math import comb
SP=sys.argv[1]; NC=comb(35,7); f=np.memmap(f"{SP}/vT.bin",dtype=np.float32,mode='r',shape=(11,NC)); ex=np.fromfile(f"{SP}/excl.bin",dtype=np.uint8).astype(bool); WIN=5292/188286560
def enum(n,k):
    if k==1: return np.arange(n,dtype=np.int8)[:,None]
    low=enum(n-1,k-1); return np.concatenate([np.concatenate([low[:comb(m,k-1)],np.full((comb(m,k-1),1),m,np.int8)],1) for m in range(k-1,n)])
T=enum(35,7); M=np.zeros(NC,np.uint64)
for i in range(7): M|=np.uint64(1)<<T[:,i].astype(np.uint64)
P=[list(map(int,l.split()))[1:] for l in open('final/plan_28.txt')]; mask=lambda t: np.uint64(sum(1<<(x-1) for x in t)); mx=np.zeros(NC,np.uint8)
for t in P: mx=np.maximum(mx,np.bitwise_count(M&mask(t)))
v=np.array(f[2],dtype=float)/WIN; LAST=mask((5,9,26,30,31,33,34)); al=np.bitwise_count(M&LAST)
rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t)))
print("net EUR if tier 3 hits: average ticket %.0f; the 28 played tickets: mean %.0f, lowest %.0f, highest %.0f"%(v.mean(),np.mean([v[rk(t)] for t in P]),min(v[rk(t)] for t in P),max(v[rk(t)] for t in P)))
def best(ok,lim):
    C=np.nonzero(ok)[0]; C=C[np.argsort(-v[C],kind='stable')]; w=v[C]; X=M[C]; top=[-1,None]; n=len(C)
    def rec(ch,s,J):
        k=4-len(ch)
        if k==1:
            if len(J) and s+w[J[0]]>top[0]: top[0]=s+w[J[0]]; top[1]=ch+[J[0]]
            return
        for q in range(len(J)-k+1):
            j=J[q]
            if s+w[J[q:q+k]].sum()<=top[0]: break
            nx=J[q+1:]; nx=nx[:300000]; rec(ch+[j],s+w[j],nx[np.bitwise_count(X[nx]&X[j])<=lim])
    rec([],0.,np.arange(min(n,300000))); return top[0],[int(C[i]) for i in top[1]]
out={}
for lim in (2,3,4):
    for nm,cond in (("any",al<=7),("last<=2",al<=2),("last 1-2",(al>=1)&(al<=2))):
        s,r=best(~ex&(mx<=lim)&cond,lim); out[f"{lim} {nm}"]=dict(mean_net=s/4,tickets=[(T[i]+1).tolist() for i in r]); print(f"overlap <= {lim}, numbers of the last draw {nm:9s}: exact max of the mean net if tier 3 hits {s/4:8.1f} EUR ",out[f'{lim} {nm}']['tickets'])
json.dump(out,open('results/plus4/bounds.json','w'),indent=0)
for lim in (3,4): np.save(f"{SP}/ok4_{lim}.npy",np.nonzero(~ex&(mx<=lim))[0])
