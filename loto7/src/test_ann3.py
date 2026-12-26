#!/usr/bin/env python3
"""Main optimiser (ann3.c) against the exhaustive optimum on tiny lotteries; for at most 3 tickets the pair+triple formula is exact (inclusion-exclusion). Also the fifth case of test_optimiser.py."""
import sys, subprocess, itertools, json, os, numpy as np
from math import comb
SP=sys.argv[1]; bad=0
def joint(V,fn):
    D=np.array([sum(1<<x for x in c) for c in itertools.combinations(range(V),7)],dtype=np.int64); pc=np.bitwise_count; o=open(fn,'w')
    win=lambda t:[(pc(D&t)>=4)|(((pc(D&t)==3)|(pc(D&t)==0))&(t>>b&1==1)) for b in range(V)]; free=[(D>>b&1)==0 for b in range(V)]; seen={}
    S=[int(sum(1<<x for x in c)) for c in itertools.combinations(range(V),7)]; a=S[0]; W={}
    w=lambda t: W.setdefault(t,np.array(win(t))&np.array(free))
    for t in S:
        k=(a&t).bit_count()
        if k<=2 and ('p',k) not in seen: seen['p',k]=int((w(a)&w(t)).sum())
    for k in range(3): o.write(f"2 {k} {seen.get(('p',k),0)}\n")
    rng=np.random.default_rng(1); I=[t for t in S if (a&t).bit_count()<=2]
    for _ in range(200000):
        b,c=I[rng.integers(len(I))],I[rng.integers(len(I))]
        if (b&c).bit_count()>2: continue
        q=((a&b).bit_count(),(a&c).bit_count(),(b&c).bit_count(),(a&b&c).bit_count())
        if q not in seen: seen[q]=int((w(a)&w(b)&w(c)).sum()); W.pop(b,None); W.pop(c,None); o.write("3 %d %d %d %d %d\n"%(*q,seen[q]))
    o.close()
rng=np.random.default_rng(7)
for V,N,fix,weighted in ((16,3,1,0),(15,2,0,1),(16,2,0,1)):
    nc=comb(V,7); j=f"{SP}/tj{V}.txt"; joint(V,j); wf=f"{SP}/taw{V}.f32"; (rng.random(nc)*(4000 if weighted else 0)).astype(np.float32).tofile(wf); z=f"{SP}/taz{V}.f32"; np.zeros(nc,np.float32).tofile(z)
    ex=json.loads(subprocess.run([f"{SP}/tiny",str(V),str(N),"2",str(fix)]+([wf] if weighted else []),capture_output=True,text=True).stdout); exe=f"{SP}/ann_t"; subprocess.run(["gcc","-O3","-march=native","-fopenmp",f"-DN={N}",f"-DV={V}","-DCX=0","-DCY=0","-o",exe,"src/ann3.c","-lm"],check=True)
    subprocess.run([exe,j,wf,z,"0,-10,20,0,0,0","1.8","1e-6","0","0","0","0","0","3e6","0.003","0.00001","3","11",f"{SP}/tao"],stdout=subprocess.DEVNULL,check=True); r=[]; w=np.fromfile(wf,dtype=np.float32); rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t)))
    for k in range(3):
        f=f"{SP}/tao_{k}.txt"; S=[list(map(int,l.split()))[1:] for l in open(f)]; c=json.loads(subprocess.run([f"{SP}/eval",f,str(V)],capture_output=True,text=True).stdout)['ev_any']; r.append(c+sum(float(w[rk(t)]) for t in S))
    ok=abs(max(r)-ex['best_objective'])<.02; bad+=not ok; print(f"7 of {V}, {N} tickets, overlap <= 2{', weighted' if weighted else ''}: {ex['sets_tried']} sets tried, optimum {ex['best_objective']:.3f} | ann3: "+" ".join(f"{x:.3f}" for x in r)+("  PASS" if ok else "  FAIL"),flush=True)
print("ALL PASS" if not bad else f"{bad} FAILED")
