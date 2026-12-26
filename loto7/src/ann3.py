#!/usr/bin/env python3
"""ann3 plus exact counts: ann3.py SP c0,..,c5 K1 K3 F1 P1 F3 P3 iters T0 T1 runs seed outprefix [start]"""
import sys, subprocess, json, time, numpy as np
from math import comb
SP=sys.argv[1]; COEF=sys.argv[2]; A=sys.argv[3:]; t=time.time(); out=A[11]; runs=int(A[9])
r=subprocess.run([f"{SP}/ann3","results/joint.txt",f"{SP}/T_w1x.f32",f"{SP}/T_w3x.f32",COEF,"1.8"]+A,capture_output=True,text=True); t=time.time()-t
if r.returncode: print(r.stderr); sys.exit(1)
w1=np.fromfile(f"{SP}/T_w1.f32",dtype=np.float32); w3=np.fromfile(f"{SP}/T_w3.f32",dtype=np.float32); rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t))); R=[]
for k in range(runs):
    f=f"{out}_{k}.txt"; S=[list(map(int,l.split()))[1:] for l in open(f)]; e=json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout); R.append((e['any'],sum(float(w1[rk(t)]) for t in S),sum(float(w3[rk(t)]) for t in S),f,e['max_overlap']))
R.sort(reverse=True); print(f"ann3 K1 {A[0]} K3 {A[1]} F1 {A[2]} F3 {A[4]} iters {A[6]} T {A[7]}-{A[8]} runs {runs} seed {A[10]}: {t:.0f}s")
for x in R: print(f"   any {x[0]/188286560:.5f} w1 {x[1]:.4f} w3 {x[2]:.4f} overlap {x[4]} {x[3]}")
