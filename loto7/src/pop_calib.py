#!/usr/bin/env python3
"""Held-out calibration of the pair model: 3-fold CV with a fixed uniform share eps; slope of log(W/uniform) on log(prediction/uniform) in held-out draws.
usage: pop_calib.py eps fold tau taub"""
import sys; sys.path.insert(0,'src')
from popfeat import *
eps,fold,tau,taub=float(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4])
d,D,b,W,S=load(); n=len(d); ix=np.arange(n); te=ix[ix%3==fold]; tr=np.setdiff1d(ix,te); TT,Z,X,XZ,names,mean,sd=build(D,b,["pair"])
sub=lambda ii:([t[ii] for t in TT],[x[ii] for x in X])
a,c=sub(tr); mus,loss0=make(a,Z,c,XZ,W[tr],S[tr],tau,taub,jnp.array(sd)); L=np.log(eps/(1-eps))
def fixp(p): q=dict(p); q["leps"]=jnp.array(L); return q
loss=(lambda p: loss0(fixp(p))) if eps>0 else loss0
p,v,it=fit(loss,len(names),iters=90); p=fixp(p) if eps>0 else p
a,c=sub(te); m2,_=make(a,Z,c,XZ,W[te],S[te],tau,taub,jnp.array(sd)); mu=np.array(m2(p)); mu0=S[te][:,None]*np.array(P0v)
out=dict(eps=eps,fold=fold,tau=tau,taub=taub,test=score(mu,W[te],p),pred=np.log(mu/mu0).tolist(),obs=np.log((W[te]+.5)/(mu0+.5)).tolist(),mu0=mu0.tolist())
json.dump(out,open(f"results/popcv/calib_e{eps}_f{fold}.json","w")); print(eps,fold,out['test'][0])
