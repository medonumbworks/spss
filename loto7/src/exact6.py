#!/usr/bin/env python3
"""Tier 3 (exactly 6 hits, no bonus) for single tickets, exact and independent of the C programs: all 7 x 28 x 27 = 5,292 winning outcomes of every ticket,
the crowd's expected winners of tiers 6 and 5+1 summed over all 189 and 567 tickets, number of other winners negative binomial, pools merged when 6 would pay less than 5+1.
usage: exact6.py S u sets.txt [models]    sets.txt: "label n1..n7"; without `models` the averaged model mbag.txt, with it also each of the 24 refits (standard errors)."""
import sys, json, glob, numpy as np
from math import comb, lgamma
SP="/tmp/claude-0/s/825534497922/scratchpad"; S,u=float(sys.argv[1]),float(sys.argv[2]); L=[l.split() for l in open(sys.argv[3]) if l.strip()]; NC=comb(35,7)
def allt(k,n):
    if k==1: return np.arange(n,dtype=np.uint8)[:,None]
    a=allt(k-1,n-1); return np.concatenate([np.concatenate([a[:comb(m,k-1)],np.full((comb(m,k-1),1),m,np.uint8)],1) for m in range(k-1,n)])
T=allt(7,35); M=np.zeros(NC,np.int64)
for i in range(7): M|=np.int64(1)<<T[:,i].astype(np.int64)
assert (np.diff(M)>0).all()                    # masks are increasing, so a ticket is found by its mask
def net(g): return g-(.1*np.clip(g-100,0,1400)+.15*np.clip(g-1500,0,2500)+.2*np.clip(g-4000,0,66000)+.3*np.clip(g-70000,0,None))
def index(t):                                  # for one ticket: ranks of all crowd tickets of tier 6 and 5+1 for each winning outcome
    t=[x-1 for x in t]; out=[x for x in range(35) if x not in t]; I6=[]; I51=[]
    for m in t:
        for y in out:
            D=[x for x in t if x!=m]+[y]; dm=sum(1<<x for x in D); O=[x for x in range(35) if x not in D]
            a=np.array([[dm-(1<<d)+(1<<z) for z in O] for d in D],dtype=np.int64)                       # 7 x 28
            pr=np.array([dm-(1<<D[i])-(1<<D[j]) for i in range(7) for j in range(i)],dtype=np.int64)      # 21
            zz=np.array([[(1<<b)|(1<<z) if b!=z else 0 for z in O] for b in O],dtype=np.int64)            # 28 x 28
            c=pr[:,None,None]+zz[None]; I6.append(a); I51.append(c); 
    I6=np.searchsorted(M,np.array(I6)); c=np.array(I51); r=np.searchsorted(M,c).astype(np.int32); np.minimum(r,NC-1,out=r); own=np.array([[x for x in range(35) if x not in ([z for z in t if z!=m]+[y])].index(m) for m in t for y in out])
    return I6.astype(np.int32),r,own
DG=~np.eye(28,dtype=bool); lg=np.vectorize(lgamma)
def nb(lam,al,n):
    r=1/al; k=np.arange(n); c=np.exp(lg(k+r)-lgamma(r)-lg(k+1)); q=lam[...,None]/(r+lam[...,None]); return c*np.exp(r*np.log(r/(r+lam)))[...,None]*q**k
def value(P,al6,al51,ix):
    I6,I51,own=ix; W=P[I6]; l6=S*(W.sum((1,2))[:,None]-W.sum(1)); Q=(P[I51]*DG).sum((1,3)); l51=S*Q                 # rows: 196 draws, columns: 28 bonus numbers
    ok=np.ones(l6.shape,bool); ok[np.arange(len(own)),own]=False; l6=l6[ok]; l51=l51[ok]; assert len(l6)==5292
    p6=nb(l6,al6,60); p51=nb(l51,al51,120); k=np.arange(60); m=np.arange(120); g=np.where((m[None]>0)&(13*m[None]<3*(k[:,None]+1)),16*u/(k[:,None]+1+m[None]),13*u/(k[:,None]+1))
    e=np.einsum('ok,om,km->o',p6,p51,net(g)); gr=np.einsum('ok,om,km->o',p6,p51,g); return e.mean(),gr.mean(),l6.mean(),p6[:,0].mean()
def probs(rows,al=None):
    P=np.zeros(NC)
    for v in rows:
        th,be=v[1:36],np.r_[0,v[36:57],np.zeros(20)]; s=np.zeros(NC)
        for i in range(7):
            s+=th[T[:,i]]
            for j in range(i+1,7): s+=be[T[:,j]-T[:,i]]
        s=np.exp(s); P+=(v[0]/NC+(1-v[0])*s/s.sum())/len(rows)
    return P
if __name__=="__main__":
    F=open(SP+"/mbag.txt").read().split("\n"); m=int(F[0]); rows=[np.array(list(map(float,l.split()))) for l in F[1:1+m]]; AL=list(map(float,F[1+m].split())); IX=[index([int(x) for x in l[1:8]]) for l in L]
    P=probs(rows); res=[value(P,AL[1],AL[2],ix) for ix in IX]; lab=sorted({l[0] for l in L},key=[l[0] for l in L].index)
    for l,r in zip(L,res): 
        if len(L)<=40: print(f"  {l[0]:9s} {' '.join(x.rjust(2) for x in l[1:8])}   net if tier 3 hits {r[0]:7.1f} EUR   gross {r[1]:7.1f}   expected other winners {r[2]:.2f}   P(only winner) {r[3]:.3f}")
    G={a:[i for i,l in enumerate(L) if l[0]==a] for a in lab}
    for a,i in G.items(): z=np.array([res[j] for j in i]).mean(0); print(f"  mean of {a:9s} ({len(i)} tickets): net {z[0]:.1f}  gross {z[1]:.1f}  other winners {z[2]:.2f}  P(only winner) {z[3]:.3f}")
    if len(sys.argv)>4:
        from multiprocessing import Pool
        def one(v): p=probs([v]); return [value(p,AL[1],AL[2],ix)[0] for ix in IX]
        with Pool(3) as p: B=np.array(p.map(one,rows,chunksize=1))
        g={a:B[:,i].mean(1) for a,i in G.items()}; ref=lab[0]
        for a in lab: d=g[ref]-g[a]; print(f"  over the {m} refits: {a:9s} net {g[a].mean():.0f} +- {g[a].std(ddof=1):.0f}"+("" if a==ref else f"    {ref} minus {a}: {d.mean():+.0f} +- {d.std(ddof=1):.0f}  (larger in {int((d>0).sum())} of {m})"))
