#!/usr/bin/env python3
"""Optimiser test on tiny lotteries (4 of 12 and 4 of 13), where every possible set of 4 tickets is tried by brute force."""
import numpy as np, subprocess, json, itertools, os, sys
SP=os.environ.get('L6','/tmp/claude-0/s/825534497922/scratchpad/l6'); ok=True
from concurrent.futures import ThreadPoolExecutor
def one(a):
    N,win,seed,lam=a; T=np.array(list(itertools.combinations(range(N),4))); rng=np.random.default_rng(seed); th=rng.normal(0,.03,N); V=1+th[T].sum(1)+rng.normal(0,.02,len(T)); o=np.argsort(-V); c=np.zeros(len(T),dtype=[('m','u8'),('v','f8')]); c['m']=(1<<T[o]).sum(1); c['v']=V[o]; f=f'{SP}/tiny_{N}_{seed}_{lam}.bin'; c.tofile(f)
    b,s=subprocess.run([SP+'/brute',f,str(len(T)),str(win),str(lam)],capture_output=True,text=True).stdout.split(); g=max(json.loads(subprocess.run([f'{SP}/opt{N}',f,str(len(T)),'4',str(lam),str(k),'1','3'],capture_output=True,env=dict(os.environ,MG='1e9'),text=True).stdout)['obj'] for k in (1,2,3)); os.remove(f); return N,win,seed,lam,float(b),int(s),g
with ThreadPoolExecutor(3) as p:
    for N,win,seed,lam,b,s,g in p.map(one,[(12,3,1,0.),(12,3,2,.002),(12,3,3,.01),(13,2,4,.001),(13,2,5,.004)]): k=abs(b-g)<1e-7; ok&=k; print("PASS" if k else "FAIL",f"4 of {N}, prize from {win} hits, lam {lam}: best of all {s:,} sets {b:.6f}, optimiser {g:.6f}")
print("ALL PASS" if ok else "SOME FAIL"); sys.exit(not ok)
