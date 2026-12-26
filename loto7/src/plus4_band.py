#!/usr/bin/env python3
"""Candidates for band4.c: every allowed ticket that can appear in a set of 4 inside the band.  usage: plus4_band.py SP lim band [played]"""
import sys, json, subprocess, numpy as np
from math import comb
SP,lim,band=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); NC=comb(35,7); f=np.memmap(f"{SP}/vT.bin",dtype=np.float32,mode='r',shape=(11,NC)); WIN=5292/188286560
C=np.load(f"{SP}/ok4_{lim}.npy"); v=np.array(f[2][C],dtype=float)/WIN; o=np.argsort(-v,kind='stable')[:6000]; C=C[o]; v=v[o]
def unrank(r):
    t=[]; r=int(r)
    for k in range(7,0,-1):
        x=k-1
        while comb(x+1,k)<=r: x+=1
        t.append(x+1); r-=comb(x,k)
    return sorted(t)
T=[unrank(r) for r in C]; X=np.array([sum(1<<(x-1) for x in t) for t in T],dtype=np.uint64); keep=np.array([len({5,9,26,30,31,33,34}&set(t))<=2 for t in T])
top4=json.load(open('results/plus4/bounds.json'))[f"{lim} last<=2"]['mean_net']*4; F=(1-band)*top4
top=[0]                                    # exact best compatible triple
for i in range(len(v)):
    if 3*v[i]<=top[0]: break
    J=np.arange(i+1,len(v)); J=J[np.bitwise_count(X[J]&X[i])<=lim]
    for q,j in enumerate(J):
        if v[i]+2*v[j]<=top[0]: break
        K=J[q+1:]; h=np.nonzero(np.bitwise_count(X[K]&X[j])<=lim)[0]
        if len(h) and v[i]+v[j]+v[K[h[0]]]>top[0]: top[0]=v[i]+v[j]+v[K[h[0]]]
need=F-top[0]; n=int((v>=need).sum()); assert n<len(v); idx=[i for i in range(n) if keep[i]]
print(f"overlap <= {lim}: exact best mean {top4/4:.1f}, band {band:.1%} -> sum >= {F:.1f}; best triple {top[0]:.1f}; every member needs >= {need:.1f} EUR: {n} tickets, {len(idx)} of them with at most 2 numbers of the last draw")
fn=f"{SP}/cand4_{lim}.txt"; open(fn,'w').write("".join(f"{v[i]:.6f} "+" ".join(map(str,T[i]))+"\n" for i in idx)); pf=f"{SP}/played28.txt"; open(pf,'w').write(open('final/plan_28.txt').read())
r=subprocess.run([f"{SP}/band4",pf,fn,str(lim),repr(F-1e-6),f"{SP}/band4_{lim}.txt"],capture_output=True,text=True); print(r.stderr.strip()); assert r.returncode==0
A=np.loadtxt(f"{SP}/band4_{lim}.txt",ndmin=2); m5=A[:,1].max(); print("sets",len(A),"| draws with >=5: best",int(m5),"worst",int(A[:,1].min()),"| any prize: best %.5f %% worst %.5f %%"%(A[:,2].max()/1882865.60,A[:,2].min()/1882865.60))
B=A[A[:,1]>=m5*(1-0.001)]; B=B[np.argsort(-B[:,2])]; print("sets whose chance of 5 or better is within 0.1 % of the best:",len(B)); out=[]
for lab,Q in (("chosen order: 5 or better within 0.1 %, then any prize",B[:5]),("highest any prize in the band",A[np.argsort(-A[:,2])][:2]),("highest amount",A[np.argsort(-A[:,0])][:1])):
    print(lab)
    for r in Q: t=[T[idx[int(i)]] for i in r[4:]]; print("   mean net %.1f  >=5: %d (%.6f %%)  any: %d (%.5f %%)  max overlap %d "%(r[0]/4,r[1],r[1]/67245.20,r[2],r[2]/1882865.60,r[3]),t); out.append(dict(rule=lab,mean_net=r[0]/4,ge5_draws=int(r[1]),any_outcomes=int(r[2]),max_overlap=int(r[3]),tickets=t))
json.dump(out,open(f'results/plus4/band_{lim}.json','w'),indent=0)
