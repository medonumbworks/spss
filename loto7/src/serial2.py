#!/usr/bin/env python3
"""One-parameter form of the anomaly: P(overlap k) ~ hypergeometric(k) * exp(-phi*(k-mean)^2).  phi estimated on Loto 7 (7/35, since Oct 2018), tested unchanged
on independent data: Loto 6/45 in the same period, Loto 6/45 before, and the old 7/39 game."""
import sys; sys.path.insert(0,'src'); sys.argv=['x',sys.argv[1]]
import numpy as np, pandas as pd
from math import comb
import importlib; R=importlib.import_module('replicate')
from scipy.optimize import minimize_scalar
def law(V,k): return np.array([comb(k,j)*comb(V-k,k-j)/comb(V,k) for j in range(k+1)])
def tilt(p,phi): m=(p*np.arange(len(p))).sum(); q=p*np.exp(-phi*(np.arange(len(p))-m)**2); return q/q.sum()
def ovs(D): return np.array([len(set(D[i][1])&set(D[i-1][1])) for i in range(1,len(D))])
d=pd.read_csv('data/draws.csv'); A=[(r.date,[r.n1,r.n2,r.n3,r.n4,r.n5,r.n6,r.n7]) for r in d.itertuples()]
l7=R.clean(R.parse('l7'),7,39)[0]; l6=R.clean(R.parse('l6'),6,45)[0]
sets={'7/35 2018-10..2026':(ovs(A),law(35,7)),'6/45 2018-10..2026':(ovs([x for x in l6 if x[0]>='2018-10-10']),law(45,6)),'6/45 2010..2018-10':(ovs([x for x in l6 if x[0]<'2018-10-10']),law(45,6)),'7/39 2006..2018-09':(ovs(l7),law(39,7))}
def ll(o,p,phi): return float(np.log(tilt(p,phi)[o]/p[o]).sum())
o,p=sets['7/35 2018-10..2026']; f=minimize_scalar(lambda x:-ll(o,p,x),bounds=(-.5,1),method='bounded'); phi=f.x; h=len(o)//2
print("phi on 7/35:",round(phi,3),"gain",round(-f.fun,2)); 
for a,b,n in ((o[:h],o[h:],'first half -> second half'),(o[h:],o[:h],'second half -> first half')):
    x=minimize_scalar(lambda x:-ll(a,p,x),bounds=(-.5,1),method='bounded').x; print("  phi from",n,round(x,3),"gain on the other half",round(ll(b,p,x),2))
for k,(o,p) in sets.items():
    x=minimize_scalar(lambda x:-ll(o,p,x),bounds=(-.5,1),method='bounded'); se=1/np.sqrt((ll(o,p,x.x)*2-ll(o,p,x.x+.02)-ll(o,p,x.x-.02))/.0004)
    print(f"{k:22s} n={len(o):4d} own phi {x.x:+.3f} (se {se:.3f}), log-likelihood gain with phi={phi:.3f}: {ll(o,p,phi):+.2f}; with half of it: {ll(o,p,phi/2):+.2f}")
