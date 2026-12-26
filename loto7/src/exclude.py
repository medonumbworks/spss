#!/usr/bin/env python3
"""Tickets that are never proposed (bytes[C(35,7)] in colex order). The popularity model describes the crowd as a whole;
single famous tickets can be played far more often than it says, so these are left out:
 - every ticket sharing 6 or 7 numbers with one of the 856 drawn sets since October 2018 (main numbers), or 7 of the 8 drawn numbers incl. the bonus;
 - arithmetic progressions, 4 or more consecutive numbers, 4 or more numbers with a common difference (inside the ticket) of 1..10 in one chain,
   5 or more numbers in one row or column of a 5..10 column grid, 4 or more numbers with the same last digit, all numbers <= 12 or all >= 24."""
import csv, numpy as np, sys
from math import comb
NC=comb(35,7); 
T=np.zeros((NC,7),dtype=np.int8); t=list(range(7)); r=0
B=np.array([[comb(n,k) for k in range(9)] for n in range(40)],dtype=np.int64)
# colex enumeration, vectorised: build from combinations of the largest element
def enum(n,k):
    if k==1: return np.arange(n,dtype=np.int8)[:,None]
    parts=[]
    low=enum(n-1,k-1)            # colex: tickets with largest element m use the first C(m,k-1) rows of low
    for m in range(k-1,n): c=comb(m,k-1); parts.append(np.concatenate([low[:c],np.full((c,1),m,np.int8)],1))
    return np.concatenate(parts)
T=enum(35,7); assert len(T)==NC
rk=sum(B[T[:,i].astype(int),i+1] for i in range(7)); assert (rk==np.arange(NC)).all()
M=np.zeros(NC,dtype=np.uint64)
for i in range(7): M|=np.uint64(1)<<T[:,i].astype(np.uint64)
ex=np.zeros(NC,dtype=bool); info={}
past=[]
for r in csv.DictReader(open('data/draws.csv')): past.append(([int(r[f'n{k}'])-1 for k in range(1,8)],int(r['bonus'])-1))
pop=lambda x: np.bitwise_count(x)
a=np.zeros(NC,dtype=bool)
for d,b in past:
    m=np.uint64(sum(1<<x for x in d)); a|=pop(M&m)>=6; a|=pop(M&(m|np.uint64(1<<b)))>=7
info['near a past draw']=int(a.sum()); ex|=a
def longest_chain(step):
    X=M; c=np.ones(NC,dtype=np.int8); cur=M.copy()
    for k in range(2,8): cur=cur&(M>>np.uint64(step*(k-1))); c[cur!=0]=k
    return c
c1=longest_chain(1)>=4; info['4+ consecutive']=int(c1.sum()); ex|=c1
a=np.zeros(NC,dtype=bool)
for s in range(2,11): a|=longest_chain(s)>=4
info['4+ in an arithmetic chain, step 2-10']=int(a.sum()); ex|=a
a=np.zeros(NC,dtype=bool)
for w in range(5,11):
    for q in range(w): a|=pop(M&np.uint64(sum(1<<x for x in range(35) if x%w==q)))>=5
    for q in range(35//w+1): a|=pop(M&np.uint64(sum(1<<x for x in range(35) if x//w==q)))>=5
info['5+ in one row or column of a grid']=int(a.sum()); ex|=a
a=np.zeros(NC,dtype=bool)
for q in range(10): a|=pop(M&np.uint64(sum(1<<x for x in range(35) if (x+1)%10==q)))>=4
info['4+ same last digit']=int(a.sum()); ex|=a
a=(T[:,6]<12)|(T[:,0]>=23); info['all <=12 or all >=24']=int(a.sum()); ex|=a
ex.astype(np.uint8).tofile(sys.argv[1]); np.save(sys.argv[1]+'.masks.npy',M); print(info,"excluded",int(ex.sum()),f"of {NC} ({ex.mean():.1%})")
