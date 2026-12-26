#!/usr/bin/env python3
"""Robust tier 3 amount R(t) = mean over 4 crowd models of sum_f w_f * net(t | model, floor f), w from held-out draws.
Step 1: cheap proxy for all allowed tickets, step 2: exact values (direct6) for every ticket near the top, step 3: exact best sum of four per overlap limit."""
import sys, json, subprocess, numpy as np
from math import comb, lgamma
SP=sys.argv[1]; CUT=float(sys.argv[2]); NC=comb(35,7); S,u=131823.,594.5; MOD=["bag","pair_eps30","pair_run","gap_row10_col10"]; W=json.load(open('results/plus4/floor_weights.json')); FL,WF=W['floors'],np.array(W['weights']); m0=S*189/NC
tax=lambda g: g-(.1*np.clip(g-100,0,1400)+.15*np.clip(g-1500,0,2500)+.2*np.clip(g-4000,0,66000))
def G(a):
    l=np.linspace(.2,30,3000); r=1/a; k=np.arange(80); lg=np.array([lgamma(x+r)-lgamma(r)-lgamma(x+1) for x in k]); q=l[:,None]/(r+l[:,None]); p=np.exp(lg+r*np.log(r/(r+l))[:,None]+k*np.log(q)); return l,(p*tax(13*u/(k+1))).sum(1)
idx=np.load(f"{SP}/ok4_4.npy"); prox=np.zeros(len(idx))
for m in MOD:
    al=np.fromfile(f"{SP}/raw_{m}.f64",dtype=np.float64)[NC:][1]; x,y=G(al); l=np.memmap(f"{SP}/px_{m}.f32",dtype=np.float32,mode='r')[idx]
    for f,w in zip(FL,WF): prox+=w*np.interp(np.maximum(l,f*m0),x,y)/len(MOD)
print("allowed tickets (at most 4 numbers in common with each of the 28):",len(idx),"proxy max %.0f"%prox.max(),{c:int((prox>=c).sum()) for c in (3000,2950,2900,2850,2800,2750,2700)})
sel=np.nonzero(prox>=CUT)[0]; print("exact values for",len(sel),"tickets with proxy >=",CUT)
def unrank(r):
    t=[]; r=int(r)
    for k in range(7,0,-1):
        x=k-1
        while comb(x+1,k)<=r: x+=1
        t.append(x+1); r-=comb(x,k)
    return sorted(t)
T=[unrank(r) for r in idx[sel]]; open(SP+"/rob.txt","w").write("".join(" ".join(map(str,t))+"\n" for t in T))
o=subprocess.run([SP+"/direct6","exact",repr(S),repr(u),SP+"/rob.txt",",".join(map(str,FL))]+[f"{SP}/raw_{m}.f64" for m in MOD],capture_output=True,text=True,check=True).stdout
A=np.array([l.split() for l in o.strip().split("\n")],dtype=float)[:,7:].reshape(len(T),len(MOD),len(FL),3); R=(A[:,:,:,0]@WF).mean(1); d=R-prox[sel]; print("exact minus proxy: mean %.1f, range %.1f to %.1f"%(d.mean(),d.min(),d.max()))
np.savez(SP+"/rob.npz",T=np.array(T,dtype=np.int8),R=R,A=A,rank=idx[sel])
print("exact R: max %.1f; counts"%R.max(),{c:int((R>=c).sum()) for c in (3000,2950,2900,2850,2800,2750)})
o=np.argsort(-R)[:8]
for i in o: print("  ",T[i],"R %.0f"%R[i],"main model %.0f"%A[i,0,0,0],"others",A[i,1:,0,0].round(0).tolist(),"floor 0.6:",A[i,:,2,0].round(0).tolist())
