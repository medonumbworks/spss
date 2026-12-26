#!/usr/bin/env python3
"""Independent check of the money figures of a ticket set (no code shared with econ.c / value.c).
E[net from tier t] = sum over my tickets of P(tier t) * E[net payout | ticket hits t].  Outcomes are sampled inside each tier; for every sampled
outcome the crowd's expected winners per tier are summed EXACTLY over all 6,724,520 tickets by popcounts, the numbers of other winners are drawn at
random (gamma-Poisson with the fitted dispersion), and the pools are shared by counting winners one by one, with my own other winning tickets included.
usage: mc_check.py model.txt S J P61 u set.txt n_per_tier seed"""
import sys, numpy as np, time
from math import comb
mf,S,J,P61,u,sf,n,seed=sys.argv[1],*map(float,sys.argv[2:6]),sys.argv[6],int(sys.argv[7]),int(sys.argv[8]); rng=np.random.default_rng(seed); NC=comb(35,7)
def allt(k,n):
    if k==1: return np.arange(n,dtype=np.uint8)[:,None]
    a=allt(k-1,n-1); return np.concatenate([np.concatenate([a[:comb(m,k-1)],np.full((comb(m,k-1),1),m,np.uint8)],1) for m in range(k-1,n)])
T=allt(7,35); M=np.zeros(NC,np.uint64)
for i in range(7): M|=np.uint64(1)<<T[:,i].astype(np.uint64)
L=open(mf).read().split("\n"); m=int(L[0]); P=np.zeros(NC)
for l in L[1:1+m]:
    v=np.array(list(map(float,l.split()))); eps,th,be=v[0],v[1:36],np.r_[0,v[36:57],np.zeros(20)]; s=np.zeros(NC)
    for i in range(7):
        s+=th[T[:,i]]
        for j in range(i+1,7): s+=be[T[:,j]-T[:,i]]
    s=np.exp(s); P+=(eps/NC+(1-eps)*s/s.sum())/m
AL=dict(zip(["6+1","6","5+1","5","4+1","4","3+1","0+1"],map(float,L[1+m].split()))); P32=P.astype(np.float64)
mine=np.array([sum(1<<(int(x)-1) for x in l.split()[1:8]) for l in open(sf) if l.strip()],dtype=np.uint64); one=lambda x: np.uint64(1<<int(x))
def net(g):                                   # tax by bands on one prize
    t=0.
    for lo,hi,r in ((100,1500,.10),(1500,4000,.15),(4000,70000,.20),(70000,1e18,.30)): t+=r*max(0.,min(g,hi)-lo)
    return g-t
KQ={"7":(7,0),"6+1":(6,1),"6":(6,0),"5+1":(5,1),"5":(5,0),"4+1":(4,1),"4":(4,0),"3+1":(3,1),"0+1":(0,1)}; CNT={"7":1,"6+1":7,"6":189,"5+1":567,"5":7371,"4+1":12285,"4":102375,"3+1":102375,"0+1":296010}
def cls(k,h): return {(7,0):"7",(6,1):"6+1",(6,0):"6",(5,1):"5+1",(5,0):"5",(4,1):"4+1",(4,0):"4",(3,1):"3+1",(0,1):"0+1"}.get((int(k),int(h)))
t0=time.time(); tot=0; var=0; out={}
for t,(k,q) in KQ.items():
    if t=="0+1": out[t]=(len(mine)*CNT[t]/NC,0,0); tot+=out[t][0]; continue
    N=n*(4 if t in("6","5+1") else 1); x=[]; big=0
    for a in range(N):
        i=rng.integers(len(mine)); tk=[z for z in range(35) if int(mine[i])>>z&1]; ot=[z for z in range(35) if z not in tk]; rng.shuffle(tk); rng.shuffle(ot)
        if q: b=tk[0]; D=tk[1:1+k]+ot[:7-k]
        else: D=tk[:k]+ot[:7-k]; b=ot[7-k]
        d=np.uint64(sum(1<<z for z in D)); hit=np.bitwise_count(M&d); hb=(M>>np.uint64(b))&np.uint64(1); own={}
        for z in mine: c=cls(int(z&d).bit_count(),int(z>>np.uint64(b))&1); own[c]=own.get(c,0)+1
        assert own.get(t,0)>=1
        lam=lambda c: S*P32[(hit==KQ[c][0])&(hb==KQ[c][1])].sum() if c!="7" else S*P32[hit==7].sum()
        def draw(c):
            l=lam(c); return rng.poisson(l if c=="7" else l*rng.gamma(1/AL[c],AL[c]))
        w={c:draw(c)+own.get(c,0) for c in ({"7":["7"],"6+1":["6+1"],"6":["6","5+1"],"5+1":["6","5+1"],"5":["5"],"4+1":["4+1","4"],"4":["4+1","4"],"3+1":["3+1"]}[t])}
        if t=="7": g=J/w["7"]
        elif t=="6+1": g=P61/w["6+1"]
        elif t in("6","5+1"):
            p6,p51=13*u,3*u
            if w["6"]==0: p51+=p6; p6=0
            elif w["5+1"] and p6/w["6"]<p51/w["5+1"]: z=(p6+p51)/(w["6"]+w["5+1"]); p6,p51=z*w["6"],z*w["5+1"]
            g=(p6/w["6"]) if t=="6" else p51/w["5+1"]
        elif t=="5": g=10*u/w["5"]
        elif t in("4+1","4"):
            p41,p4=3*u,14*u
            if w["4"] and w["4+1"] and p41/w["4+1"]<p4/w["4"]: z=(p41+p4)/(w["4+1"]+w["4"]); p41,p4=z*w["4+1"],z*w["4"]
            g=p41/w["4+1"] if t=="4+1" else p4/w["4"]
        else: g=7*u/w["3+1"]
        x.append(net(g)); big+=g>=50000
    x=np.array(x); c=len(mine)*CNT[t]/NC; out[t]=(c*x.mean(),c*x.std(ddof=1)/np.sqrt(N),c*big/N); tot+=c*x.mean(); var+=(c*x.std(ddof=1))**2/N
print(f"set {sf}: outcomes sampled per tier {n} (x4 for 6 and 5+1), {time.time()-t0:.0f}s")
for t,(a,b,c) in out.items(): print(f"  {t:4s} net {a:.4f} ± {b:.4f}"+(f"   P(this tier pays >= 50,000) {c:.4e}" if t in("7","6+1") else ""))
print(f"  sum of tiers {tot:.4f} ± {var**.5:.4f}")
