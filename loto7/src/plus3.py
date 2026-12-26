#!/usr/bin/env python3
"""Exact choice of 3 extra tickets next to the 25 already played. Every allowed ticket is examined.
1) max sum of P(6+1 prize >= 50,000) (P(7) and the second chance are equal for all); 2) inside 0.1 % of the total P(>= 50,000): max net value of 7 and 6+1; 3) inside 1 % of that: max exact P(any prize) of all 28."""
import sys, itertools, json, numpy as np
from math import comb
SP=sys.argv[1]; NC=comb(35,7); v=np.fromfile(f"{SP}/vT.bin",dtype=np.float32).reshape(11,NC); ex=np.fromfile(f"{SP}/excl.bin",dtype=np.uint8).astype(bool)
w1=v[0].astype(float)*1e6; big=v[1].astype(float)+v[9]; n7=v[9]; n61=v[1]
def alln(k,n):
    if k==1: return np.arange(n,dtype=np.uint8)[:,None]
    a=alln(k-1,n-1); return np.concatenate([np.concatenate([a[:comb(m,k-1)],np.full((comb(m,k-1),1),m,np.uint8)],1) for m in range(k-1,n)])
T=alln(7,35); M=np.zeros(NC,np.uint64)
for i in range(7): M|=np.uint64(1)<<T[:,i].astype(np.uint64)
P=[list(map(int,l.split()))[1:] for l in open('final/plan.txt')]; pm=[np.uint64(sum(1<<(x-1) for x in t)) for t in P]; ok=~ex
for m in pm: ok&=np.bitwise_count(M&m)<=2
C=np.nonzero(ok)[0]; print("allowed tickets with at most 2 numbers in common with each of the 25:",len(C)); m=M[C]; a=w1[C]; b=big[C]
print("single best P50 %.5f  best net(7 and 6+1) %.5f EUR; average ticket %.5f %.5f"%(a.max(),b.max(),w1.mean(),big.mean()))
def best(w,keep=lambda i,j,k:True):
    o=np.argsort(-w); W=w[o]; X=m[o]; top=(-1,None); n=len(o)
    for i in range(n):
        if 3*W[i]<=top[0]: break
        J=i+1+np.nonzero(np.bitwise_count(X[i+1:]&X[i])<=2)[0]
        for jj,j in enumerate(J):
            if W[i]+2*W[j]<=top[0]: break
            K=J[jj+1:]; h=np.nonzero(np.bitwise_count(X[K[:20000]]&X[j])<=2)[0]
            if len(h):
                k=K[h[0]]; s=W[i]+W[j]+W[k]
                if s>top[0]: top=(s,(o[i],o[j],o[k]))
    return top
A=best(a); B=best(b); sh=lambda t:[ (T[C[i]]+1).tolist() for i in t]
print("exact max sum P50 (1e-6): %.5f"%A[0],sh(A[1]),"net %.5f"%sum(b[i] for i in A[1])); print("exact max net of 7 and 6+1: %.5f EUR"%B[0],sh(B[1]),"P50 %.5f"%sum(a[i] for i in B[1]))
F1=A[0]-0.106; F2=.99*B[0]; print("floors: P50 %.4f net %.5f"%(F1,F2))
# all triples inside both floors: every member must reach F2 - 2*max
o=np.argsort(-b); o=o[b[o]>=F2-2*b.max()]; print("tickets that can appear in such a triple:",len(o)); X=m[o]; bb=b[o]; aa=a[o]; R=[]
for i in range(len(o)):
    if 3*bb[i]<F2: break
    J=i+1+np.nonzero(np.bitwise_count(X[i+1:]&X[i])<=2)[0]
    for jj,j in enumerate(J):
        if bb[i]+2*bb[j]<F2: break
        K=J[jj+1:]; K=K[bb[K]>=F2-bb[i]-bb[j]]; K=K[(np.bitwise_count(X[K]&X[j])<=2)&(aa[K]+aa[i]+aa[j]>=F1)]; R+= [(i,j,k) for k in K]
print("triples inside both floors:",len(R)); np.save(f"{SP}/plus3_R.npy",np.array([[int(C[o[x]]) for x in r] for r in R],dtype=np.int64))
U=sorted({x for r in R for x in r}); print("distinct tickets in them:",len(U))
