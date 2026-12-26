#!/usr/bin/env python3
"""Final search with cryptographic seeds (restartable; one JSON line per stage in results/crypto/log.jsonl).
Chain = random start -> two refinements of the best member, all by ann3 (pair+triple stand-in), every result recounted exactly.
variant u: every allowed ticket; variant t: in addition at most 2 numbers from the last draw (free tie-breaker, used only if it costs nothing).
usage: final.py SP chains iters"""
import sys, os, json, secrets, subprocess, itertools, time, numpy as np
from math import comb
SP,CH,IT=sys.argv[1],int(sys.argv[2]),sys.argv[3]; F1,F3=29.30,15.295; LAST=(5,9,26,30,31,33,34); LOG="results/crypto/log.jsonl"
w1=np.fromfile(f"{SP}/T_w1x.f32",dtype=np.float32); w3=np.fromfile(f"{SP}/T_w3x.f32",dtype=np.float32); ex=np.fromfile(f"{SP}/excl.bin",dtype=np.uint8); rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t)))
if not os.path.exists(f"{SP}/excl_t.bin"):
    L=set(LAST); bad=np.zeros(len(w1),bool); B=[[comb(v,k) for k in range(8)] for v in range(36)]
    rest=[x for x in range(1,36) if x not in L]
    for k in range(3,8):
        for a in itertools.combinations(sorted(L),k):
            R=np.array(list(itertools.combinations(rest,7-k)),dtype=np.int64).reshape(comb(len(rest),7-k),7-k); T=np.sort(np.concatenate([np.tile(np.array(a,dtype=np.int64),(len(R),1)),R],axis=1),axis=1); p=np.zeros(len(T),np.int64); b=np.array(B,dtype=np.int64)
            for i in range(7): p+=b[T[:,i]-1,i+1]
            bad[p]=True
    a=w1.copy(); a[bad]=-1000; a.tofile(f"{SP}/T_w1x_t.f32"); a=w3.copy(); a[bad]=-1000; a.tofile(f"{SP}/T_w3x_t.f32"); e=ex.copy(); e[bad]=1; e.tofile(f"{SP}/excl_t.bin"); print("tickets with >=3 numbers of the last draw:",int(bad.sum()),"allowed left:",int((a>-900).sum()),flush=True)
def ev(f):
    S=[list(map(int,l.split()))[1:] for l in open(f) if l.strip()]; e=json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout)
    return dict(file=f,any=e['any'],p_any=e['any']/e['outcomes'],w1=sum(float(w1[rk(t)]) for t in S),w3=sum(float(w3[rk(t)]) for t in S),overlap=e['max_overlap'],max_last=max(len(set(t)&set(LAST)) for t in S))
ok=lambda e: e['w1']>=F1-1e-3 and e['w3']>=F3-2e-3 and e['overlap']<=2
done={(d['variant'],d['chain'],d['stage']):d for d in map(json.loads,open(LOG))} if os.path.exists(LOG) else {}
for ch in range(CH):
    for var in ("t","u"):
        suf="_t" if var=="t" else ""; start=None
        for st,T in enumerate((("0.12","0.002"),("0.05","0.0015"),("0.03","0.001"))):
            d=done.get((var,ch,st))
            if d is None:
                seed=secrets.randbits(62); o=f"results/crypto/{var}{ch}_{st}"; co=open('results/coef.txt').read(); t0=time.time()
                subprocess.run([f"{SP}/ann3","results/joint.txt",f"{SP}/T_w1x{suf}.f32",f"{SP}/T_w3x{suf}.f32",co,"1.8","0","0",str(F1),"8",str(F3+.002),"14",IT,*T,"4",str(seed),o]+([start] if start else []),stdout=subprocess.DEVNULL,check=True)
                s=[ev(f"{o}_{k}.txt") for k in range(4)]; d=dict(variant=var,chain=ch,stage=st,seed=seed,T=T,iters=IT,start=start,coef=co,seconds=round(time.time()-t0),sets=s); open(LOG,'a').write(json.dumps(d)+"\n")
                print(var,ch,st," ".join(f"{e['p_any']:.5f}{'' if ok(e) else '*'}" for e in sorted(s,key=lambda e:-e['any'])),f"{d['seconds']}s",flush=True)
            c=[e for e in d['sets'] if ok(e)] or d['sets']; b=max(c,key=lambda e:e['any'])
            if start is None or b['any']>=prev: start,prev=b['file'],b['any']
