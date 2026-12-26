#!/usr/bin/env python3
"""Raw crowd tables (probability of every ticket) from fitted alternative models.  usage: raw_models.py SP name ...   (name `bag` = averaged main model)"""
import sys, json, numpy as np
from math import comb
SP=sys.argv[1]; NC=comb(35,7)
def enum(n,k):
    if k==1: return np.arange(n,dtype=np.int8)[:,None]
    low=enum(n-1,k-1); return np.concatenate([np.concatenate([low[:comb(m,k-1)],np.full((comb(m,k-1),1),m,np.int8)],1) for m in range(k-1,n)])
T=enum(35,7); PAIR=[(i,j) for i in range(7) for j in range(i+1,7)]
for nm in sys.argv[2:]:
    if nm=="bag":
        F=open(SP+"/mbag.txt").read().split("\n"); m=int(F[0]); al=list(map(float,F[1+m].split())); P=np.zeros(NC)
        for l in F[1:1+m]:
            v=np.array(list(map(float,l.split()))); be=np.r_[0,v[36:57],np.zeros(20)]; s=v[1:36][T].sum(1)
            for i,j in PAIR: s+=be[T[:,j]-T[:,i]]
            s=np.exp(s); P+=(v[0]/NC+(1-v[0])*s/s.sum())/m
    else:
        J=json.load(open(f"results/plus4/models/{nm}.json")); b=dict(zip(J['names'],J['beta'])); al=J['alpha']; s=np.array(J['theta'])[T].sum(1); d=np.diff(T,axis=1)
        be=np.array([0]+[b.get(f"pd{g}",0) for g in range(1,35)]); ga=np.array([0]+[b.get(f"gap{g}",0) for g in range(1,36)]); r10,c10=b.get("samerow10",0),b.get("samecol10",0); R=T//10; C=T%10
        for i,j in PAIR: s+=be[T[:,j]-T[:,i]]+r10*(R[:,i]==R[:,j])+c10*(C[:,i]==C[:,j])
        s+=ga[d].sum(1)+b.get("run3",0)*((d[:,1:]==1)&(d[:,:-1]==1)).sum(1)
        if "adj2" in b: a=(d==1).sum(1); s+=b["adj2"]*a*(a-1)/2
        s=np.exp(s-s.max()); P=J['eps']/NC+(1-J['eps'])*s/s.sum()
    assert abs(P.sum()-1)<1e-9
    with open(f"{SP}/raw_{nm}.f64","wb") as f: P.astype(np.float64).tofile(f); np.array(al,dtype=np.float64).tofile(f)
    print(nm,"relative popularity min %.3f max %.1f"%(P.min()*NC,P.max()*NC),"dispersion of tier 3 %.3f"%al[1])
