"""Held-out check of the effect the plan relies on: draws grouped by the number of neighbouring pairs among the 7 drawn numbers; predicted and observed winners relative to a uniform crowd."""
import sys; sys.path.insert(0,'src')
import json, numpy as np
from popmodel import load
d,D,b,W,S=load(); n=len(d); adj=np.array([(np.diff(np.sort(x))==1).sum() for x in np.array(D)]); T=["6+1","6","5+1","5","4+1","4","3+1","0+1"]
P=np.zeros((n,8));O=np.zeros((n,8));M=np.zeros((n,8)); ix=np.arange(n)
for f in range(3):
    j=json.load(open(f"results/popcv/calib_e0.02_f{f}.json")); te=ix[ix%3==f]; P[te]=j['pred']; O[te]=j['obs']; M[te]=j['mu0']
print("neighbouring pairs in the draw | draws | predicted / observed winners relative to a uniform crowd (± from the spread between draws)")
for a in range(0,6):
    g=(adj==a) if a<4 else (adj>=4); 
    if a>4 or g.sum()==0: continue
    out=[]
    for k in (1,2,3,4,5,6):
        pr=(np.exp(P[g,k])*M[g,k]).sum()/M[g,k].sum(); w=(np.exp(O[g,k])*(M[g,k]+.5)-.5); ob=w.sum()/M[g,k].sum(); r=w-np.exp(P[g,k])*M[g,k]; se=np.sqrt((r**2).sum())/M[g,k].sum(); out.append(f"{T[k]} {pr:.2f}/{ob:.2f}±{se:.2f}")
    print(f"  {'4+' if a==4 else a:>2} | {g.sum():3d} | "+"  ".join(out))
