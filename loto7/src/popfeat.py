#!/usr/bin/env python3
"""General log-linear popularity model  log P(T) = sum theta_i + X(T) beta + const, mixed with a uniform part eps.
Expected winners per draw and tier = S * sum of P over the tickets of that tier. The small tiers are summed exactly,
the big ones over a fixed random sample of tickets (NS per draw and tier), the normaliser over NZ random tickets.
"""
import sys; sys.path.insert(0,'src')
import numpy as np, pandas as pd, jax, jax.numpy as jnp, itertools, json, time
from math import comb
jax.config.update("jax_enable_x64", True)
from popmodel import load, TIERS, P0, NC, P0v, nb_ll
NS=3000; NZ=300000
C=lambda n,k: np.array(list(itertools.combinations(range(n),k)),dtype=np.int16).reshape(-1,k)
COMB={(7,3):C(7,3),(7,4):C(7,4),(7,5):C(7,5),(7,6):C(7,6),(27,1):C(27,1),(27,2):C(27,2),(27,3):C(27,3)}
def tier_tickets(D,b,t,rng):
    R=np.array([x for x in range(35) if x not in set(D)|{b}])
    k={"6+1":6,"6":6,"5+1":5,"5":5,"4+1":4,"4":4,"3+1":3,"0+1":0}[t]; q=1 if "+" in t else 0; m=7-k-q
    if t=="0+1": M=np.argsort(rng.random((NS,27)),axis=1)[:,:6]; return np.sort(np.concatenate([R[M],np.full((NS,1),b)],1),1)
    A=COMB[(7,k)]; B=COMB[(27,m)] if m>0 else np.zeros((1,0),dtype=int); tot=len(A)*len(B)
    ix=np.arange(tot) if tot<=600 else rng.choice(tot,NS,replace=False)
    parts=[np.array(D)[A[ix//len(B)]],R[B[ix%len(B)]].reshape(len(ix),m)]
    if q: parts.append(np.full((len(ix),1),b))
    return np.sort(np.concatenate(parts,1),1)
def features(T,groups):
    """T (...,7) sorted 0-based; returns list of (name, array)"""
    out=[]; d=np.diff(T,axis=-1); n=T+1
    if "gap" in groups:
        for g in range(1,13): out.append((f"gap{g}",(d==g).sum(-1)))
    if "pair" in groups:
        pd_=[(T[...,j]-T[...,i]) for i in range(7) for j in range(i+1,7)]
        for g in range(1,22): out.append((f"pd{g}",sum((x==g).astype(np.int16) for x in pd_)))
    for w in (5,6,7,8,9,10):
        if f"row{w}" in groups:
            r=T//w; out.append((f"samerow{w}",sum((r[...,i]==r[...,j]).astype(np.int16) for i in range(7) for j in range(i+1,7))))
        if f"col{w}" in groups:
            c=T%w; out.append((f"samecol{w}",sum((c[...,i]==c[...,j]).astype(np.int16) for i in range(7) for j in range(i+1,7))))
        if f"vadj{w}" in groups:
            out.append((f"vadj{w}",sum(((T[...,j]-T[...,i])==w).astype(np.int16) for i in range(7) for j in range(i+1,7))))
            out.append((f"diagR{w}",sum((((T[...,j]-T[...,i])==w+1)&(T[...,i]%w!=w-1)).astype(np.int16) for i in range(7) for j in range(i+1,7))))
            out.append((f"diagL{w}",sum((((T[...,j]-T[...,i])==w-1)&(T[...,i]%w!=0)).astype(np.int16) for i in range(7) for j in range(i+1,7))))
            out.append((f"hadj{w}",sum((((T[...,j]-T[...,i])==1)&(T[...,i]%w!=w-1)).astype(np.int16) for i in range(7) for j in range(i+1,7))))
    if "quad" in groups:
        odd=(n%2).sum(-1); out.append(("odd2",(odd-3.6)**2)); low=(n<=12).sum(-1); out.append(("low2",(low-2.4)**2))
        s=(n.sum(-1)-126)/26.0; out.append(("sum2",s**2)); hi=(n>31).sum(-1); out.append(("hi31",(hi==0).astype(float)))
    if "run" in groups:
        out.append(("run3",((d[...,1:]==1)&(d[...,:-1]==1)).sum(-1)))
    return out
def build(D,b,groups,seed=7):
    rng=np.random.default_rng(seed); TT=[]; 
    for t in TIERS: TT.append(np.stack([tier_tickets(D[i],b[i],t,rng) for i in range(len(D))]).astype(np.int8))
    Z=np.sort(np.argsort(rng.random((NZ,35)),axis=1)[:,:7],1).astype(np.int8)
    names=[]; X=[]; mean=None
    fz=features(Z.astype(np.int16),groups); names=[a for a,_ in fz]; XZ=np.stack([v for _,v in fz],-1).astype(np.float32) if fz else np.zeros((NZ,0),np.float32)
    mean=XZ.mean(0); sd=XZ.std(0)
    for T in TT:
        f=features(T.astype(np.int16),groups); X.append((np.stack([v for _,v in f],-1).astype(np.float32)-mean) if f else np.zeros(T.shape[:2]+(0,),np.float32))
    return TT,Z,X,XZ-mean,names,mean,sd
def make(TT,Z,X,XZ,W,S,tau,taub,sd):
    W=jnp.array(W); S=jnp.array(S); TT=[jnp.array(t) for t in TT]; X=[jnp.array(x) for x in X]; Z=jnp.array(Z); XZ=jnp.array(XZ)
    def mus(par):
        th=(par["theta"]-par["theta"].mean()).astype(jnp.float32); be=par["beta"].astype(jnp.float32)
        lz=th[Z].sum(-1)+XZ@be; mz=lz.max(); zbar=jnp.exp(lz-mz).astype(jnp.float64).mean()          # mean weight over all tickets
        eps=jax.nn.sigmoid(par["leps"]); cols=[]
        for j,t in enumerate(TIERS):
            l=th[TT[j]].sum(-1)+X[j]@be; r=jnp.exp(l-mz).astype(jnp.float64).mean(-1)/zbar               # mean relative popularity of the tier's tickets
            cols.append(S*P0[t]/NC*(eps+(1-eps)*r))
        return jnp.stack(cols,1)
    def loss(par):
        mu=mus(par); al=jnp.exp(par["la"]); 
        return -(nb_ll(W,mu,al[None,:]).sum())+0.5*(par["theta"]**2).sum()/tau**2+0.5*((par["beta"]*sd)**2).sum()/taub**2+0.5*((par["la"]+6)**2).sum()/4+0.5*(par["leps"]+1)**2/4
    return mus,loss
def fit(loss,nf,iters=150,start=None):
    import jaxopt
    par=start or {"theta":jnp.zeros(35),"beta":jnp.zeros(nf),"leps":jnp.array(-1.5),"la":-6.0*jnp.ones(len(TIERS))}
    sol=jaxopt.LBFGS(fun=jax.jit(loss),maxiter=iters,tol=1e-3,jit=True).run(par); return sol.params,float(sol.state.value),int(sol.state.iter_num)
def score(mu,W,p):
    al=np.exp(np.array(p["la"])); ll=float(np.array(nb_ll(jnp.array(W),jnp.array(mu),jnp.array(al)[None,:])).sum())
    return round(ll,1),{k:round(float(np.std(np.log((W[:,j]+.5)/(mu[:,j]+.5)))),3) for j,k in enumerate(TIERS) if k!="6+1"}
if __name__=="__main__":
    groups=sys.argv[1].split(",") if sys.argv[1]!="none" else []; fold=sys.argv[2]; tau=float(sys.argv[3]); taub=float(sys.argv[4])
    d,D,b,W,S=load(); n=len(d); ix=np.arange(n); te=ix[ix%3==int(fold)] if fold in "012" else (ix[200:] if fold=="last" else ix[:0]); tr=np.setdiff1d(ix,te)
    t0=time.time(); TT,Z,X,XZ,names,mean,sd=build(D,b,groups); t1=time.time()
    sub=lambda ii:([t[ii] for t in TT],[x[ii] for x in X])
    a,c=sub(tr); mus,loss=make(a,Z,c,XZ,W[tr],S[tr],tau,taub,jnp.array(sd)); p,v,it=fit(loss,len(names)); mu=np.array(mus(p))
    out={"groups":groups,"fold":fold,"tau":tau,"taub":taub,"loss":round(v,1),"iter":it,"eps":round(float(jax.nn.sigmoid(p["leps"])),3),"train":score(mu,W[tr],p)}
    if len(te): a,c=sub(te); m2,_=make(a,Z,c,XZ,W[te],S[te],tau,taub,jnp.array(sd)); out["test"]=score(np.array(m2(p)),W[te],p)
    out["beta"]={k:round(float(x),3) for k,x in zip(names,p["beta"])}; out["sec"]=[round(t1-t0,1),round(time.time()-t1,1)]
    print(json.dumps(out))
