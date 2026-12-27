#!/usr/bin/env python3
"""Shape rules (sum, odd/even, low/high, neighbours, last digits, decades, birthdays): share of draws in the shape against the exact share of all 8,145,060 combinations."""
import sys; sys.path.insert(0,'src'); import numpy as np, pandas as pd; from crowdlib import alltickets
from scipy.stats import binomtest
A=alltickets().astype(np.int16)+1; d=pd.read_csv('data/draws.csv'); X=d[[f'n{i}' for i in range(1,7)]].values
def F(T): 
    g=np.diff(T,axis=1); odd=(T%2).sum(1); s=T.sum(1); dec=np.stack([((T-1)//9==k).any(1) for k in range(5)],1).sum(1); ld=np.sort(T%10,1); return {
 'sum 110-160':(s>=110)&(s<=160),'odd 2-4':(odd>=2)&(odd<=4),'no neighbours':(g>1).all(1),'2+ neighbour pairs':(g==1).sum(1)>=2,'all <=31':T[:,5]<=31,'low (<=22) 2-4':((T<=22).sum(1)>=2)&((T<=22).sum(1)<=4),'5 of 5 ninths':dec==5,'<=3 ninths':dec<=3,'different last digits':(np.diff(ld,axis=1)>0).all(1),'range >=30':T[:,5]-T[:,0]>=30,'has 7':(T==7).any(1)}
a,x=F(A),F(X); ps=[]
for k in a: p=a[k].mean(); r=binomtest(int(x[k].sum()),len(X),p).pvalue; ps.append(r); print(f"  {k:22s} all combinations {p*100:6.2f} %   draws {x[k].mean()*100:6.2f} %   p = {r:.3f}")
print("smallest p of",len(ps),"rules: %.3f, Bonferroni %.3f"%(min(ps),min(1,min(ps)*len(ps))))
