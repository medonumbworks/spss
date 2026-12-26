#!/usr/bin/env python3
"""Final popularity fit (features: number weights + pair distances 1-21) on all draws, and bootstrap refits over draws. Restartable: one file per seed.
usage: pop_boot.py outdir seed0 seed1 tau taub   (seed 0 = all draws, others = resampled draws)"""
import sys; sys.path.insert(0,'src')
from popfeat import *
import os
out,s0,s1,tau,taub=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]); os.makedirs(out,exist_ok=True)
d,D,b,W,S=load(); n=len(d); TT,Z,X,XZ,names,mean,sd=build(D,b,["pair"])
start=None
for s in range(s0,s1):
    f=f"{out}/boot_{s:03d}.json"
    if os.path.exists(f): start=None; continue
    ix=np.arange(n) if s==0 else np.random.default_rng(1000+s).integers(0,n,n)
    mus,loss=make([t[ix] for t in TT],Z,[x[ix] for x in X],XZ,W[ix],S[ix],tau,taub,jnp.array(sd)); p,v,it=fit(loss,len(names),iters=120,start=start)
    if start is None: start=p
    th=np.array(p["theta"]-p["theta"].mean())
    json.dump(dict(seed=s,tau=tau,taub=taub,loss=v,iters=it,eps=float(jax.nn.sigmoid(p["leps"])),theta=th.tolist(),beta=np.array(p["beta"]).tolist(),alpha=np.exp(np.array(p["la"])).tolist()),open(f+".tmp","w")); os.replace(f+".tmp",f); print(s,round(v,1),it,flush=True)
