#!/usr/bin/env python3
"""Popularity model: a ticket T is chosen with probability  eps/C(35,7) + (1-eps) * prod w_i / e7(w)  (optionally times gamma^(adjacent pairs)).
Counts per tier ~ quasi-Poisson / negative binomial with mean S*P_tier(D,b). S is known exactly from the prize fund.
Shrinkage: theta_i = log w_i ~ Normal(0, tau^2).  Everything is computed exactly through elementary symmetric polynomials."""
import numpy as np, pandas as pd, jax, jax.numpy as jnp
from math import comb
jax.config.update("jax_enable_x64", True)
TIERS = ["6+1","6","5+1","5","4+1","4","3+1","0+1"]
P0 = {"7":1,"6+1":7,"6":189,"5+1":567,"5":7371,"4+1":12285,"4":102375,"3+1":102375,"0+1":296010}
NC = comb(35,7)
def load(path="data/pools.csv"):
    d = pd.read_csv(path); d = d[d.sales.notna() & (d["w0+1"]>0)].reset_index(drop=True)
    draws = pd.read_csv("data/draws.csv").set_index("date")
    D = np.array([[draws.loc[x, f"n{i}"] for i in range(1,8)] for x in d.date]) - 1
    b = np.array([draws.loc[x, "bonus"] for x in d.date]) - 1
    W = d[["w"+t for t in TIERS]].values.astype(float)
    return d, D, b, W, d.sales.values
def esp(x, K):
    """elementary symmetric polynomials e_0..e_K of the entries of x (1-d)"""
    e = jnp.zeros(K+1).at[0].set(1.0)
    def step(e, xi): return e.at[1:].add(xi*e[:-1]), None
    e, _ = jax.lax.scan(step, e, x); return e
def tier_probs(w, D, b):
    """probability of each tier (order TIERS) for ONE product-weight ticket, draw D (7 idx), bonus b"""
    inD = jnp.zeros(35).at[D].set(1.0); inb = jnp.zeros(35).at[b].set(1.0)
    eD = esp(w*inD, 7); eR = esp(w*(1-inD-inb), 7); wb = w[b]; Z = esp(w, 7)[7]
    return jnp.stack([eD[6]*wb, eD[6]*eR[1], eD[5]*wb*eR[1], eD[5]*eR[2], eD[4]*wb*eR[2], eD[4]*eR[3], eD[3]*wb*eR[3], wb*eR[6]])/Z
probs = jax.jit(jax.vmap(tier_probs, in_axes=(None,0,0)))
P0v = jnp.array([P0[t] for t in TIERS], dtype=float)/NC
def mean_counts(par, D, b, S):
    w = jnp.exp(par["theta"] - par["theta"].mean()); eps = jax.nn.sigmoid(par["leps"])
    return S[:,None]*(eps*P0v + (1-eps)*probs(w, D, b))
def nb_ll(W, mu, alpha):
    """negative binomial log likelihood, variance mu + alpha*mu^2"""
    r = 1/alpha
    from jax.scipy.special import gammaln
    return gammaln(W+r)-gammaln(r)-gammaln(W+1)+r*jnp.log(r/(r+mu))+W*jnp.log(mu/(r+mu))
def fit(D, b, W, S, tau, eps_fixed=None, iters=400, seed=0):
    import jaxopt
    D=jnp.array(D); b=jnp.array(b); W=jnp.array(W); S=jnp.array(S)
    def loss(par):
        p = dict(par)
        if eps_fixed is not None: p["leps"] = jnp.log(eps_fixed/(1-eps_fixed)) if eps_fixed>0 else -40.0
        mu = mean_counts(p, D, b, S); alpha = jnp.exp(par["la"])
        return -(nb_ll(W, mu, alpha[None,:]).sum()) + 0.5*(par["theta"]**2).sum()/tau**2 + 0.5*((par["la"]+7)**2).sum()/9 + 0.5*(par["leps"]+1)**2/9
    par = {"theta": jnp.zeros(35), "leps": jnp.array(-1.0), "la": -7*jnp.ones(len(TIERS))}
    sol = jaxopt.LBFGS(fun=loss, maxiter=iters, tol=1e-7).run(par)
    p = sol.params
    if eps_fixed is not None: p = dict(p); p["leps"] = jnp.array(np.log(eps_fixed/(1-eps_fixed)) if eps_fixed>0 else -40.0)
    return p, float(sol.state.value), loss
