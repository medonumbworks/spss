#!/usr/bin/env python3
"""LP upper bound for given lam (draw-coverage weight). covered <= 20*194130 - 400*(190-p) - 3700*p + (draws with 3+ winning tickets correction): the bound here is for the pair form
   F = sum V - lam*3300*p, p = pairs of tickets with a common number; exact any-prize numbers come from the search.  usage: bound_run.py tab.npz lam out.npz [maxit]"""
import sys; sys.path.insert(0,'src'); from lpbound import *; from exclude import mask
tab,lam,out=sys.argv[1],float(sys.argv[2]),sys.argv[3]; V=np.load(tab)['V'].copy(); V[mask()]=-1e9; r=solve(V,20,lam*3300,maxit=int(sys.argv[4]) if len(sys.argv)>4 else 60,nth=2); np.savez(out,**r); print("lam",lam,"LP",r['lp'],"proven bound",r['bound'],"support",(r['x']>1e-6).sum())
