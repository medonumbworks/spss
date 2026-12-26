#!/usr/bin/env python3
"""Convergence check of the final popularity fit: continue the full-data fit from the stored solution. usage: pop_conv.py boot.json tau taub iters out.json"""
import sys; sys.path.insert(0,'src')
from popfeat import *
import jaxopt
j=json.load(open(sys.argv[1])); tau,taub,it=float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); d,D,b,W,S=load(); s=j['seed']; n=len(d); ix=np.arange(n) if s==0 else np.random.default_rng(1000+s).integers(0,n,n)
TT,Z,X,XZ,names,mean,sd=build(D,b,["pair"]); mus,loss=make([t[ix] for t in TT],Z,[x[ix] for x in X],XZ,W[ix],S[ix],tau,taub,jnp.array(sd)); L=jax.jit(loss); g=jax.jit(jax.value_and_grad(loss))
p={"theta":jnp.array(j['theta']),"beta":jnp.array(j['beta']),"leps":jnp.array(np.log(j['eps']/(1-j['eps']))),"la":jnp.log(jnp.array(j['alpha']))}
v,G=g(p); print("start loss",float(v),"grad norm",{k:round(float(jnp.linalg.norm(x)),3) for k,x in G.items()},flush=True); t=time.time()
for k in range(it):
    sol=jaxopt.LBFGS(fun=L,maxiter=60,tol=1e-6,jit=True,history_size=30).run(p); p=sol.params; v,G=g(p); print(k,"loss",round(float(v),3),"grad",{q:round(float(jnp.linalg.norm(x)),3) for q,x in G.items()},"eps",round(float(jax.nn.sigmoid(p['leps'])),4),f"{time.time()-t:.0f}s",flush=True)
th=np.array(p["theta"]-p["theta"].mean()); json.dump(dict(seed=s,tau=tau,taub=taub,loss=float(v),iters=60*it,eps=float(jax.nn.sigmoid(p["leps"])),theta=th.tolist(),beta=np.array(p["beta"]).tolist(),alpha=np.exp(np.array(p["la"])).tolist()),open(sys.argv[5],"w"))
print("max change theta",np.abs(th-np.array(j['theta'])).max(),"beta",np.abs(np.array(p['beta'])-np.array(j['beta'])).max())
