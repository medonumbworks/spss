#!/usr/bin/env python3
"""Independent check in Python, no shared code with eval.c: instead of walking through all draws it LISTS, for every ticket,
all draws with at least 3 hits (as bit masks), merges the lists and counts. Unit = (draw, bonus) outcomes, total C(45,6)*39.
usage: verify.py tickets.txt"""
import sys, json, itertools, numpy as np
from math import comb
def lists(t):
    """draws with exactly k hits for k=3..6 as bit masks"""
    out=[x for x in range(1,46) if x not in t]; r={}
    for k in range(3,7):
        a=np.array([sum(1<<x for x in s) for s in itertools.combinations(t,k)],dtype=np.int64); b=np.array([sum(1<<x for x in s) for s in itertools.combinations(out,6-k)] ,dtype=np.int64)
        r[k]=(a[:,None]+b[None,:]).ravel()
    return r
def count(T):
    L=[lists(t) for t in T]; n=len(T); tot=comb(45,6)*39; res=dict(n=n,outcomes=tot); hits=[0]*7
    for k in range(3,7): hits[k]=sum(len(l[k]) for l in L)
    for k in range(3): hits[k]=n*comb(6,k)*comb(39,6-k)
    res['hits']=hits
    five=[]                                   # (draw, bonus) outcomes with 5+1: the bonus is the missing number of the ticket
    for t,l in zip(T,L):
        full=sum(1<<x for x in t); miss=full&~l[5]; b=np.round(np.log2(miss.astype(float))).astype(np.int64); assert ((1<<b)==miss).all(); five.append(l[5]*64+b)
    five=np.concatenate(five); u51=np.unique(five); d6=np.unique(np.concatenate([l[6] for l in L])); d5=np.concatenate([l[5] for l in L]); d4=np.concatenate([l[4] for l in L]); d3=np.concatenate([l[3] for l in L])
    res['pairs']={'6':hits[6]*39,'5+1':len(five),'5':hits[5]*39-len(five),'4':hits[4]*39,'3':hits[3]*39}
    # tier 5 without bonus: a draw with m tickets at 5 hits (missing numbers x1..xm) fails only for a bonus that is the missing number of all of them
    ud,c5=np.unique(d5,return_counts=True); fd,fc=np.unique(five,return_counts=True); k=np.searchsorted(ud,fd//64); allm=(fc==c5[k]).sum()
    any5=len(ud)*39-int(allm)
    s51=u51//64; in6=np.isin(s51,d6); cum51=len(d6)*39+int((~in6).sum()); a5=np.union1d(ud,d6); a4=np.union1d(a5,d4)
    al=np.concatenate([d3,d4,d5,np.concatenate([l[6] for l in L])]); ua,ca=np.unique(al,return_counts=True); nw=np.bincount(ca)*39; nw[0]=tot-len(ua)*39
    u3,c3=np.unique(d3,return_counts=True); n3=np.bincount(c3)*39; n3[0]=tot-len(u3)*39
    res['any']={'6':len(d6)*39,'5+1':len(u51),'5':any5,'4':len(np.unique(d4))*39,'3':len(u3)*39}; res['cum']={'6':len(d6)*39,'5+1':cum51,'5':len(a5)*39,'4':len(a4)*39,'3':len(ua)*39}
    res['nwin']=nw.tolist(); res['n3']=n3.tolist(); return res
if __name__=="__main__":
    T=[tuple(map(int,l.split())) for l in open(sys.argv[1]) if l.strip()]; print(json.dumps(count(T)).replace(' ',''))
