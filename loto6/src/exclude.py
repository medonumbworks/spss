#!/usr/bin/env python3
"""Tickets that are left out because groups of players like them (no cost for criteria 1, 2 and 4): past winning sets, 5 of 6 numbers of a recent (last 60) winning set, arithmetic progressions,
runs of 4+ consecutive numbers, 5+ equal last digits, 5+ multiples of the same number 3..9, 5+ numbers in one decade.  mask() -> boolean over all tickets, True = excluded."""
import sys; sys.path.insert(0,'src'); from crowdlib import *; import pandas as pd
def mask(verbose=False):
    A=alltickets().astype(np.int16)+1; out=np.zeros(N6,bool); g=np.diff(A,axis=1); al=pd.read_csv('data/draws.csv')[[f'n{i}' for i in range(1,7)]].values; r={}
    past=np.zeros(N6,bool); past[rank(al-1)]=True; r['past winning sets']=past
    inn=np.zeros(N6,bool); B=[np.isin(A,x).sum(1)>=5 for x in al[-60:]]; 
    for b in B: inn|=b
    r['5 of 6 numbers of one of the last 60 winning sets']=inn
    r['arithmetic progression']=(g==g[:,:1]).all(1); c=(g==1); r['4 or more consecutive']=(c[:,2:]&c[:,1:-1]&c[:,:-2]).any(1)
    e=np.zeros(N6,bool)
    for k in range(10): e|=(A%10==k).sum(1)>=5
    r['5+ equal last digits']=e; e=np.zeros(N6,bool)
    for k in range(3,10): e|=(A%k==0).sum(1)>=5
    r['5+ multiples of 3..9']=e; e=np.zeros(N6,bool)
    for k in range(5): e|=((A-1)//10==k).sum(1)>=5
    r['5+ numbers in one decade']=e
    for k,v in r.items():
        out|=v
        if verbose: print(f"{k}: {int(v.sum())}")
    if verbose: print("excluded in total",int(out.sum()),"of",N6)
    return out
if __name__=="__main__": mask(True)
