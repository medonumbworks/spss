#!/usr/bin/env python3
"""The final search method (src/sa.c) on tiny lotteries where every set of 4 tickets with at most one common number is tried (src/brute.c).
Ticket values have the same spread as the real table (sd about 0.008 EUR), because the price beta for double use of a pair is set in EUR."""
import numpy as np, subprocess, json, itertools, os, sys
from concurrent.futures import ThreadPoolExecutor
SP=os.environ.get('L6','/tmp/claude-0/s/825534497922/scratchpad/l6'); ok=True
def one(a):
    N,seed,pc=a; T=np.array(sorted(itertools.combinations(range(N),4),key=lambda t:t[::-1])); rng=np.random.default_rng(seed); th=rng.normal(0,.0037,N); V=(.1+th[T].sum(1)+rng.normal(0,.0025,len(T))).astype(np.float32); g=f'{SP}/tv_{N}_{seed}.f32'; V.tofile(g)
    c=np.zeros(len(T),dtype=[('m','u8'),('v','f8')]); c['m']=(1<<T).sum(1); c['v']=V; f=f'{SP}/tb_{N}_{seed}.bin'; c.tofile(f)
    b,s=subprocess.run([SP+'/brute',f,str(len(T)),'3',str(-pc)],capture_output=True,text=True).stdout.split(); r=[json.loads(subprocess.run([f'{SP}/sa{N}',g,'4',str(pc),str(k),'2','4'],capture_output=True,text=True).stdout)['F'] for k in (1,2)]; os.remove(f); os.remove(g); return N,seed,pc,float(b),int(s),r
with ThreadPoolExecutor(4) as p:
    for N,seed,pc,b,s,r in p.map(one,[(12,1,0.),(12,2,.0005),(12,3,.002),(13,4,0.),(13,5,.0005),(13,6,.002)]): k=all(abs(x-b)<1e-6 for x in r); ok&=k; print("PASS" if k else "FAIL",f"4 of {N}, price per shared number {pc}: best of all {s:,} sets {b:.6f}, search from two seeds {r}")
print("ALL PASS" if ok else "SOME FAIL"); sys.exit(not ok)
