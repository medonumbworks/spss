#!/usr/bin/env python3
"""Independent brute-force check of value.c for single tickets: enumerates the winning outcomes of the ticket itself and the competing tickets
of each outcome directly (python, no subset transforms). Exact for tiers 7, 6+1, 6, 5+1; tier 5 on a random sample of outcomes."""
import sys, numpy as np, itertools, json
from math import comb
from scipy.stats import nbinom
model,S,J,P61,u,binf=sys.argv[1],*map(float,sys.argv[2:6]),sys.argv[6]; NC=comb(35,7)
L=open(model).read().split('\n'); M=int(L[0]); par=[list(map(float,x.split())) for x in L[1:1+M]]; al=list(map(float,L[1+M].split()))
T=np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(35),7)),dtype=np.int8,count=NC*7).reshape(NC,7)
P=np.zeros(NC)
for q in par:
    th=np.array(q[1:36]); be=np.zeros(35); be[1:22]=q[36:57]; l=th[T].sum(1)
    for i in range(7):
        for j in range(i+1,7): l+=be[T[:,j]-T[:,i]]
    e=np.exp(l); P+=(q[0]/NC+(1-q[0])*e/e.sum())/M
mask=(1<<T.astype(np.int64)).sum(1); order=np.argsort(mask); ms=mask[order]
def prob(sets): m=np.array([sum(1<<x for x in s) for s in sets],dtype=np.int64); return P[order[np.searchsorted(ms,m)]]
def tax(g): g=np.asarray(g,float); return g-(.10*np.clip(np.minimum(g,1500)-100,0,None)+.15*np.clip(np.minimum(g,4000)-1500,0,None)+.20*np.clip(np.minimum(g,70000)-4000,0,None)+.30*np.clip(g-70000,0,None))
def pmf(mu,a,n): r=1/a; return nbinom.pmf(np.arange(n),r,r/(r+mu))
def mass(D,b,k,q):
    """probability mass of tickets with k hits in D, bonus on ticket iff q"""
    rest=[x for x in range(35) if x not in D and x!=b]; m=7-k-q; s=[]
    for A in itertools.combinations(D,k):
        for R in itertools.combinations(rest,m): s.append(A+R+((b,) if q else ()))
    return prob(s).sum()
def ticket_values(t):
    out=[x for x in range(35) if x not in t]; r={}
    p7=pmf(S*prob([t])[0],1e-6,40); r['net7']=(p7*tax(J/np.arange(1,41))).sum()/NC
    # 6+1: bonus is one ticket number, draw = other six + x
    e50=e=0
    for i in t:
        for x in out:
            D=tuple(sorted(set(t)-{i}|{x})); pk=pmf(S*mass(D,i,6,1),al[0],40); pay=P61/np.arange(1,41); e50+=pk[pay>=50000].sum(); e+=(pk*tax(pay)).sum()
    r['P50_61']=e50/(NC*28); r['net61']=e/(NC*28)
    # 6: draw = six of ticket + x, bonus outside
    e=0
    for i in t:
        for x in out:
            D=tuple(sorted(set(t)-{i}|{x}))
            for b in out:
                if b==x: continue
                a=pmf(S*mass(D,b,6,0),al[1],60); c=pmf(S*mass(D,b,5,1),al[2],160); K=np.arange(60)[:,None]; m=np.arange(160)[None,:]
                p6=13*u/(K+1); pay=np.where((m>0)&(3*u/np.maximum(m,1)>p6),16*u/(K+1+m),p6); e+=(a[:,None]*c[None,:]*tax(pay)).sum()
    r['net6']=e/(NC*28)
    # 5+1: sampled outcomes (567*28 in total)
    rng=np.random.default_rng(1); vals=[]
    for _ in range(300):
        hit=rng.choice(7,6,replace=False); b=t[hit[5]]; five=[t[h] for h in hit[:5]]; oth=rng.choice(out,2,replace=False); D=tuple(sorted(five+[int(x) for x in oth]))
        a=pmf(S*mass(D,b,6,0),al[1],60); c=pmf(S*mass(D,b,5,1),al[2],160); k=np.arange(60)[:,None]; m=np.arange(160)[None,:]
        p51=3*u/(m+1); pay=np.where(k==0,16*u/(m+1),np.where(13*u/np.maximum(k,1)<p51,16*u/(k+m+1),p51)); vals.append((a[:,None]*c[None,:]*tax(pay)).sum())
    r['net51']=np.mean(vals)*567/NC; r['net51_se']=np.std(vals)/np.sqrt(300)*567/NC
    return r
NM=["P50_61","net61","net6","net51","net5","net41","net4","net31","net01","net7","popularity"]
f=np.fromfile(binf,dtype=np.float32).reshape(11,NC)
rank=lambda t: sum(comb(x,i+1) for i,x in enumerate(sorted(t)))
for t in ((0,1,2,3,4,5,6),(6,8,10,16,20,26,32),(13,14,19,20,27,28,33)):
    r=ticket_values(t); i=rank(t); print([x+1 for x in t],"popularity %.4f / %.4f"%(prob([t])[0]*NC,f[10,i]))
    for k in ("net7","P50_61","net61","net6","net51"): print(f"   {k:7s} python {r[k]:.8g}  C {f[NM.index(k),i]:.8g}  ratio {r[k]/f[NM.index(k),i]:.6f}"+(f"  (sampling error {r['net51_se']/r['net51']:.4f})" if k=='net51' else ''))
