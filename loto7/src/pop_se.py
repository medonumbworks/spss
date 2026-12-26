#!/usr/bin/env python3
"""Standard error (over the bootstrap refits of the popularity model) of set values and of differences between sets.
For every ticket and tier, outcomes are sampled in which the ticket wins that tier, and the crowd's expected winners are averaged over sampled
tier tickets; the same samples are used for every model, so the spread between models is the model uncertainty.
usage: pop_se.py S J P61 u ref name=file ...   (differences are reported against set `ref`)"""
import sys, json, glob, numpy as np, time
from math import comb
S,J,P61,u=map(float,sys.argv[1:5]); ref=sys.argv[5]; sets={a.split('=')[0]:[list(map(int,l.split()))[1:8] for l in open(a.split('=')[1]) if l.strip()] for a in sys.argv[6:]}
NC=comb(35,7); F=[json.load(open('results/popmodel/full_converged.json'))]+[json.load(open(f)) for f in sorted(glob.glob('results/popboot/boot_0*.json')) if '_000' not in f]
C=np.array([m['theta']+m['beta'] for m in F],dtype=np.float32).T; eps=np.array([m['eps'] for m in F]); AL=np.mean([m['alpha'] for m in F],0); M=len(F)
def tax(g): return g-(.1*np.clip(g-100,0,1400)+.15*np.clip(g-1500,0,2500)+.2*np.clip(g-4000,0,66000)+.3*np.clip(g-70000,0,None))
I,Jx=np.triu_indices(7,1)
def feat(T):  # T (...,7) sorted 0-based
    n=T.shape[0]; X=np.zeros((n,56),dtype=np.float32); r=np.arange(n)
    for i in range(7): X[r,T[:,i]]+=1
    for a,b in zip(I,Jx): d=T[:,b]-T[:,a]; ok=d<=21; np.add.at(X,(r[ok],35+d[ok]-1),1) if False else X.__setitem__((r[ok],34+d[ok]),X[r[ok],34+d[ok]]+1)
    return X
rng=np.random.default_rng(3); Z=np.sort(np.argsort(rng.random((400000,35)),1)[:,:7],1); zl=np.exp(feat(Z)@C).mean(0)
rel=lambda T: eps+(1-eps)*np.exp(feat(T)@C)/zl          # relative popularity, one column per model
TI=[("6+1",6,1,7,1),("6",6,0,189,2),("5+1",5,1,567,3),("5",5,0,7371,4),("4+1",4,1,12285,5),("4",4,0,102375,6),("3+1",3,1,102375,7)]; NO=24; NT=300
def inv(mu,a): r=1/a; return (r/mu)*(-np.expm1(-(r-1)*np.log1p(mu*a)))/(r-1)
def tier_rel(D,b,k,q,rng):   # mean relative popularity of NT sampled tier tickets for each outcome row; returns (n,M)
    n=len(D); out=np.zeros((n,M)); R=np.argsort(rng.random((n,NT,7)),2)[:,:,:k]; H=np.take_along_axis(np.repeat(D[:,None,:],NT,1),R,2); parts=[H]; m=7-k-q
    if m: 
        full=np.array([[x for x in range(35) if x not in set(d) and x!=c] for d,c in zip(D,b)]); s=np.argsort(rng.random((n,NT,27)),2)[:,:,:m]; parts.append(np.take_along_axis(np.repeat(full[:,None,:],NT,1),s,2))
    if q: parts.append(np.repeat(b[:,None,None],NT,1))
    T=np.sort(np.concatenate(parts,2),2).reshape(-1,7); return rel(T).reshape(n,NT,M).mean(1)
def value(t,rng):
    t=np.array(sorted(t))-1; o=np.array([x for x in range(35) if x not in set(t)]); net=np.zeros(M); p50=np.zeros(M)
    pj=rel(t[None])[0]; lam=S*pj/NC; net+=tax(J)*np.exp(-lam)/NC+tax(J/2)*lam*np.exp(-lam)/NC
    for name,k,q,cnt,ai in TI:
        n=NO*(3 if k>=6 else 1); D=np.zeros((n,7),int); b=np.zeros(n,int)
        for i in range(n):
            p=rng.permutation(t); 
            if q: b[i]=p[0]; D[i]=np.sort(np.r_[p[1:1+k],rng.choice(o,7-k,replace=False)])
            else: w=rng.choice(o,8-k,replace=False); D[i]=np.sort(np.r_[p[:k],w[:-1]]); b[i]=w[-1]
        m=S*cnt/NC*tier_rel(D,b,k,q,rng); a=AL[ai-1]
        if name=="6+1": p0=np.exp(-np.log1p(m*a)/a); p1=p0*m/(1+m*a); net+=(p0*tax(P61)+p1*tax(P61/2)+(1-p0-p1)*tax(P61/3)).mean(0)*cnt/NC; p50+=p0.mean(0)*cnt/NC
        else:
            sh={"6":13,"5+1":3,"5":10,"4+1":3,"4":14,"3+1":7}[name]; x=sh*u*inv(m,a)
            if name=="5+1": m6=S*189/NC*tier_rel(D,b,6,0,rng); x=x+13*u*np.exp(-m6)*inv(m,a)
            net+=tax(x).mean(0)*cnt/NC
    return net+296010/NC,p50
t0=time.time(); R={}
for n,s in sets.items():
    rr=np.random.default_rng(11); v=[value(t,rr) for t in s]; R[n]=(sum(x[0] for x in v),sum(x[1] for x in v)*1e6)
print(f"{len(sets)} sets, {M-1} resampled models, {time.time()-t0:.0f}s   (sampled outcomes: levels carry small sampling noise, spreads do not)")
a,b=R[ref]
for n,(x,y) in R.items():
    print(f"{n:10s} net {x.mean():.3f} se {x[1:].std(ddof=1):.3f} | P50(6+1) {y.mean():.3f}e-6 se {y[1:].std(ddof=1):.3f} | minus {ref}: net {x[0]-a[0]:+.3f} ± {(x-a)[1:].std(ddof=1):.3f}, P50 {y[0]-b[0]:+.3f} ± {(y-b)[1:].std(ddof=1):.3f} e-6")
