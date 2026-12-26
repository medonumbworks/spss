#!/usr/bin/env python3
"""Final choice of the 4 tickets.  R = averaged tier 3 amount (4 crowd models, 3 cautious floors).
Order: P(tier 3) equal for all (overlap <= 4) -> R within `band` of the exact best mean 2,998.8 EUR -> fewest lost draws with 5+ (slack) -> free tie-breaker: 1 or 2 numbers of the last draw -> any prize.
usage: plus4_final.py SP band slack rule(any|1-2) [out.json]"""
import sys, json, subprocess, numpy as np
SP,band,slack,rule=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; Z=np.load(SP+"/rob.npz"); T=Z['T'].astype(int); R=Z['R']; A=Z['A']; BEST=2998.8*4; F=(1-band)*BEST
la=np.array([len({5,9,26,30,31,33,34}&set(t)) for t in T.tolist()]); ok=np.nonzero((la<=2)&((la>=1)|(rule=="any")))[0]; ok=ok[np.argsort(-R[ok])]
open(SP+f"/pf_{rule}.txt","w").write("".join("%.4f %s\n"%(R[i]," ".join(map(str,T[i]))) for i in ok))
r=subprocess.run([SP+"/pick4",SP+"/played28.txt",SP+f"/pf_{rule}.txt","4",f"{F:.4f}",str(slack),"0","0"],capture_output=True,text=True); e=[l for l in r.stderr.split("\n") if l.startswith(("smallest","sets with","too"))]; print(f"band {band:.0%}, rule {rule}, slack {slack}:"," / ".join(e))
ix={tuple(t):i for i,t in enumerate(T.tolist())}; out=[]
for l in r.stdout.strip().split("\n")[:4]:
    if not l: continue
    h,*ts=l.split("|"); h=h.split(); ts=[tuple(map(int,t.split())) for t in ts]; i=[ix[t] for t in ts]; print("   any %.5f %%  loss %s  mean R %.0f  main model %.0f  others %s  floor 0.6 %.0f  last-draw %s"%(int(h[0])/1882865.60,h[1],R[i].mean(),A[i,0,0,0].mean(),A[i,1:,0,0].mean(0).round(0).astype(int).tolist(),A[i,:,2,0].mean(),la[i].tolist()),[list(t) for t in ts]); out.append(dict(any=int(h[0]),loss=int(h[1]),R=float(R[i].mean()),tickets=ts))
if len(sys.argv)>5: json.dump(out,open(sys.argv[5],"w"))
