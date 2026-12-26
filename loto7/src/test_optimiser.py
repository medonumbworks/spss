#!/usr/bin/env python3
"""Tiny lotteries (same rules, 7 of V): exhaustive optimum over every ticket set against the two optimisers used for the real game."""
import subprocess, json, os, sys, numpy as np
from math import comb
SP=sys.argv[1]; bad=0
rng=np.random.default_rng(5); 
for V,sc in ((12,300),(16,4000)): (rng.random(comb(V,7))*sc).astype(np.float32).tofile(f"{SP}/tw{V}.f32")
CASES=[(15,3,3,1,None),(16,3,7,1,None),(16,3,2,1,None),(12,3,7,0,12),(16,2,7,0,16)]
for V,N,mo,fix,wt in CASES:
    w=f"{SP}/tw{wt}.f32" if wt else None; ex=json.loads(subprocess.run([f"{SP}/tiny",str(V),str(N),str(mo),str(fix)]+([w] if w else []),capture_output=True,text=True).stdout); ev=dict(os.environ,LOTO_V=str(V),OMP_NUM_THREADS="4"); res={}
    r=[]
    for seed in (1,2,3):
        o=f"{SP}/tiny_o{seed}.txt"; subprocess.run([f"{SP}/opt",str(seed),"2","20","0.5",str(N),str(mo),o,"-",w or "-","1e6" if w else "0","1" if w else "0","-","0","0","-"],capture_output=True,env=ev); j=json.load(open(o+".json")); r.append(j["any"]+(j["sum_w1"] if w else 0))
    res["annealing"]=r; r=[]
    for seed in (1,2,3):
        o=f"{SP}/tiny_l{seed}.txt"; subprocess.run([f"{SP}/lns",str(seed),"2",str(N),str(mo),o,"-",w or "-","20","0.5","10","2"],capture_output=True,env=ev); j=json.load(open(o+".json")); r.append(j["objective"])
    res["full neighbourhood"]=r; ok=all(abs(max(v)-ex["best_objective"])<1e-2 for v in res.values()); bad+=not ok
    print(f"7 of {V}, {N} tickets, max overlap {mo}{', weighted' if w else ''}: {ex['sets_tried']} sets tried, optimum {ex['best_objective']:.3f} ({ex['optimal_sets']} optimal sets) | "+" | ".join(f"{k}: "+" ".join(f"{x:.3f}" for x in v) for k,v in res.items())+("  PASS" if ok else "  FAIL"),flush=True)
print("ALL PASS" if not bad else f"{bad} FAILED")
