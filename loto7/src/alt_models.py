#!/usr/bin/env python3
"""Alternative crowd models fitted on all 300 draws, to see whether the choice for tier 3 survives another model form.
usage: alt_models.py name groups tau taub eps(-1 = free) iters"""
import sys; sys.path.insert(0,'src')
from popfeat import *
import popfeat; _f=popfeat.features
def _feat(T,groups):                       # adj2 = pairs of neighbouring pairs: lets the effect of neighbours bend when there are several
    out=_f(T,[g for g in groups if g!="adj2"])
    if "adj2" in groups: a=(np.diff(T,axis=-1)==1).sum(-1); out.append(("adj2",a*(a-1)//2))
    return out
popfeat.features=_feat
name,groups,tau,taub,eps,iters=sys.argv[1],sys.argv[2].split(","),float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6])
t0=time.time(); d,D,b,W,S=load(); TT,Z,X,XZ,names,mean,sd=build(D,b,groups); mus,loss0=make(TT,Z,X,XZ,W,S,tau,taub,jnp.array(sd))
def fixp(p):
    if eps<0: return p
    q=dict(p); q["leps"]=jnp.array(np.log(eps/(1-eps))); return q
p,v,it=fit((lambda p: loss0(fixp(p))),len(names),iters=iters); p=fixp(p)
out=dict(name=name,groups=groups,tau=tau,taub=taub,eps=float(jax.nn.sigmoid(p["leps"])),names=names,theta=[float(x) for x in p["theta"]],beta=[float(x) for x in p["beta"]],alpha=[float(x) for x in np.exp(np.array(p["la"]))],loss=v,iters=it,sec=round(time.time()-t0,1))
json.dump(out,open(f"results/plus4/models/{name}.json","w")); print(name,"loss %.1f iters %d eps %.3f sec %.0f"%(v,it,out['eps'],out['sec']),{k:round(x,2) for k,x in zip(names,out['beta']) if k[:3] in('gap','run','pd1','sam','adj')})
