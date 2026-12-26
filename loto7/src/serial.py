#!/usr/bin/env python3
"""Does the 'too few repeats' anomaly predict out of sample?  Model: weight r_k for an overlap of k numbers with the previous draw, r_k estimated
from earlier draws only with Dirichlet shrinkage towards the fair (hypergeometric) law; score = log likelihood gain per draw on later draws."""
import numpy as np, pandas as pd
from math import comb
d=pd.read_csv('data/draws.csv'); X=d[[f'n{i}' for i in range(1,8)]].values; n=len(d)
ov=np.array([len(set(X[i])&set(X[i-1])) for i in range(1,n)]); p=np.array([comb(7,k)*comb(28,7-k)/comb(35,7) for k in range(8)])
for a0 in (50,200,1000):
    for start in (200,428):
        g=0; 
        for i in range(start,len(ov)):
            c=np.bincount(ov[:i],minlength=8); q=(a0*p+c)/(a0+c.sum()); g+=np.log(q[ov[i]]/p[ov[i]])
        print(f"prior weight {a0:4d}, scoring from draw {start}: total log-likelihood gain {g:+.2f} on {len(ov)-start} draws (e^gain = {np.exp(g):.1f})")
h=len(ov)//2
for nm,o in (("first half",ov[:h]),("second half",ov[h:])): print(nm,"counts",np.bincount(o,minlength=8).tolist(),"expected",[round(len(o)*x,1) for x in p])
# which part of the anomaly is a lower mean (each previous ball less likely), and which is less spread
from scipy.stats import norm
m,v=ov.mean(),ov.var(ddof=1); mv=7*7/35; vv=7*(7/35)*(28/35)*(28/34)
print(f"mean {m:.3f} (fair {mv:.3f}, z={ (m-mv)/np.sqrt(vv/len(ov)):+.2f}), variance {v:.3f} (fair {vv:.3f}, ratio {v/vv:.2f})")
# weekday split: Wed->Sat (3 days) and Sat->Wed (4 days)
dow=pd.to_datetime(d.date).dt.dayofweek.values[1:]
for w,nm in ((2,"Wed draw after Sat"),(5,"Sat draw after Wed")): o=ov[dow==w]; print(nm,int((o>=3).sum()),"of",len(o),"expected",round(len(o)*p[3:].sum(),1))
# bonus number: is the previous bonus ball drawn as often as expected, and previous numbers as bonus
B=d.bonus.values; a=sum(B[i-1] in X[i] for i in range(1,n)); b=sum(B[i] in X[i-1] for i in range(1,n)); c=sum(B[i]==B[i-1] for i in range(1,n))
print("previous bonus among the 7:",a,"expected",round((n-1)/5,1)," new bonus among previous 7:",b,"expected",round((n-1)/5,1)," same bonus:",c,"expected",round((n-1)/35,1))
o8=np.array([len((set(X[i])|{B[i]})&(set(X[i-1])|{B[i-1]})) for i in range(1,n)]); q=np.array([comb(8,k)*comb(27,8-k)/comb(35,8) for k in range(9)])
print("overlap of all 8 balls",np.bincount(o8,minlength=9).tolist(),"expected",[round((n-1)*x,1) for x in q])
