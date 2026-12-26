#!/usr/bin/env python3
"""Restartable search loop: annealing with the refitted stand-in (ann3), exact recount, refit. Even rounds start at random, odd rounds from the best set inside the band.
usage: loop.py SP rounds iters F1 F3 tag"""
import sys, os, glob, json, subprocess, itertools, numpy as np
from math import comb
SP,R,IT,F1,F3,TAG=sys.argv[1],int(sys.argv[2]),sys.argv[3],float(sys.argv[4]),float(sys.argv[5]),sys.argv[6]
w1=np.fromfile(f"{SP}/T_w1x.f32",dtype=np.float32); w3=np.fromfile(f"{SP}/T_w3x.f32",dtype=np.float32); rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t))); LOG=f"results/loop/{TAG}.jsonl"
def ev(f):
    S=[list(map(int,l.split()))[1:] for l in open(f) if l.strip()]
    e=json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout); return dict(file=f,any=e['any'],p_any=e['any']/e['outcomes'],w1=sum(float(w1[rk(t)]) for t in S),w3=sum(float(w3[rk(t)]) for t in S),overlap=e['max_overlap'])
ok=lambda e: e['w1']>=F1-1e-3 and e['w3']>=F3-2e-3 and e['overlap']<=2
done=[json.loads(l) for l in open(LOG)] if os.path.exists(LOG) else []; best=max((e for d in done for e in d['sets'] if ok(e)),key=lambda e:e['any'],default=None)
if best is None:
    c=[ev(f) for f in glob.glob('results/final/r*_*.txt')+glob.glob('results/long/*_*.txt')]; best=max((e for e in c if ok(e)),key=lambda e:e['any'],default=None)
for r in range(len(done),R):
    subprocess.run(["python3","src/fitq.py",SP],stdout=subprocess.DEVNULL); co=open('results/coef.txt').read(); st=[] if r%2==0 or best is None else [best['file']]; T=("0.1","0.002") if not st else (("0.05","0.002") if r%4==1 else ("0.03","0.001")); o=f"results/loop/{TAG}_{r}"
    a=[f"{SP}/ann3","results/joint.txt",f"{SP}/T_w1x.f32",f"{SP}/T_w3x.f32",co,"1.8","0","0",str(F1),"8",str(F3+.002),"14",IT,*T,"4",str(7000+r),o]+st; subprocess.run(a,stdout=subprocess.DEVNULL)
    s=[ev(f"{o}_{k}.txt") for k in range(4)]; 
    for e in s:
        if ok(e) and (best is None or e['any']>best['any']): best=e
    open(LOG,'a').write(json.dumps(dict(round=r,seed=7000+r,T=T,iters=IT,start=st,coef=co,sets=s))+"\n"); print(r,"start" if st else "random"," ".join(f"{e['p_any']:.5f}{'' if ok(e) else '*'}" for e in sorted(s,key=lambda e:-e['any'])),"best",round(best['p_any'],5),best['file'],flush=True)
