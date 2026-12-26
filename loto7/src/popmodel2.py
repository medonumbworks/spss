#!/usr/bin/env python3
"""Popularity model with number weights AND a gap function.
P(ticket t1<...<t7) = eps/C(35,7) + (1-eps) * prod w(ti) * prod g(t(i+1)-ti) / Z .   g(d) = exp(h_d), h_d = 0 for d > G.
Tier probabilities are exact sums over all C(35,7) tickets, by dynamic programming over the last chosen number.
"""
import numpy as np, pandas as pd, jax, jax.numpy as jnp
from math import comb
jax.config.update("jax_enable_x64", True)
from popmodel import load, TIERS, P0, NC, P0v, nb_ll
# state (k hits in draw, m misses outside draw and bonus, q bonus on ticket), k+m+q <= 7
ST=[(k,m,q) for q in (0,1) for k in range(8) for m in range(8) if k+m+q<=7]; IX={s:i for i,s in enumerate(ST)}; NS=len(ST)
def shift_matrix(kind):
    A=np.zeros((NS,NS))
    for (k,m,q),i in IX.items():
        t={0:(k+1,m,q),1:(k,m+1,q),2:(k,m,q+1)}[kind]
        if t in IX: A[IX[t],i]=1
    return A
SH=jnp.array(np.stack([shift_matrix(0),shift_matrix(1),shift_matrix(2)]))
OUT=[IX[(6,0,1)],IX[(6,1,0)],IX[(5,1,1)],IX[(5,2,0)],IX[(4,2,1)],IX[(4,3,0)],IX[(3,3,1)],IX[(0,6,1)]]
FULL=jnp.array([1.0 if k+m+q==7 else 0.0 for (k,m,q) in ST])
def tier_probs(logw, gm, D, b):
    """gm[i,j] = gap factor between last number i and new number j (35x35, strictly upper), returns tier probabilities of one ticket"""
    kind=jnp.ones(35,dtype=int).at[D].set(0).at[b].set(2); w=jnp.exp(logw)
    start=jnp.zeros(NS).at[IX[(0,0,0)]].set(1.0)
    def step(F, j):                                   # F[i] = weight of partial tickets whose last number is i
        inc = start + gm[:,j] @ F                     # first number, or continue after i<j
        F = F.at[j].set(w[j]*(SH[kind[j]] @ inc)); return F, None
    F,_=jax.lax.scan(step, jnp.zeros((35,NS)), jnp.arange(35)); tot=F.sum(0)
    return tot[jnp.array(OUT)]/(tot*FULL).sum()
probs=jax.jit(jax.vmap(tier_probs,in_axes=(None,None,0,0)))
IU=np.subtract.outer(np.arange(35),np.arange(35)).T     # IU[i,j]=j-i
def gapmat(h):
    G=len(h); full=jnp.concatenate([jnp.zeros(1),h,jnp.zeros(35)])[:36]
    return jnp.where(IU>0, jnp.exp(full[jnp.clip(IU,0,35)]), 0.0)
def mean_counts(par, D, b, S):
    eps=jax.nn.sigmoid(par["leps"]); th=par["theta"]-par["theta"].mean()
    return S[:,None]*(eps*P0v+(1-eps)*probs(th,gapmat(par["h"]),D,b))
def make_loss(D,b,W,S,tau,tauh):
    D=jnp.array(D); b=jnp.array(b); W=jnp.array(W); S=jnp.array(S)
    def loss(par):
        mu=mean_counts(par,D,b,S); alpha=jnp.exp(par["la"])
        pr=0.5*(par["theta"]**2).sum()/tau**2+0.5*(par["h"]**2).sum()/tauh**2+0.5*((par["la"]+6)**2).sum()/4+0.5*(par["leps"]+1)**2/4
        return -(nb_ll(W,mu,alpha[None,:]).sum())+pr
    return loss
def fit(D,b,W,S,tau,tauh,G=5,iters=300,start=None):
    import jaxopt
    loss=make_loss(D,b,W,S,tau,tauh)
    par=start or {"theta":jnp.zeros(35),"h":jnp.zeros(G),"leps":jnp.array(-1.0),"la":-6.0*jnp.ones(len(TIERS))}
    sol=jaxopt.LBFGS(fun=loss,maxiter=iters,tol=1e-6).run(par)
    return sol.params,float(sol.state.value),loss
