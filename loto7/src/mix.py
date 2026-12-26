import numpy as np, sys, subprocess, json
from math import comb
SP=sys.argv[1]; w1=np.fromfile(f"{SP}/T_w1x.f32",dtype=np.float32); w3=np.fromfile(f"{SP}/T_w3x.f32",dtype=np.float32); ps=[]
MIX=[(1,0),(1,3),(1,10),(0,1)]
for i,(a,b) in enumerate(MIX):
    w=(a*w1+b*w3); w[w<0]=-1000; w.astype(np.float32).tofile(f"{SP}/mix{i}.f32"); ps.append(subprocess.Popen(["env","OMP_NUM_THREADS=1","python3","src/anneal_w.py",f"{SP}/mix{i}.f32","4e8","1",str(100+i),"0.01","0.0004",f"results/cover/mix{i}.txt"]))
for p in ps: p.wait()
rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t)))
for i,(a,b) in enumerate(MIX):
    S=[list(map(int,l.split()))[1:] for l in open(f"results/cover/mix{i}.txt")]; e=json.loads(subprocess.run([f"{SP}/cover","eval",f"results/cover/mix{i}.txt"],capture_output=True,text=True).stdout)
    print(f"weight {a}*w1+{b}*w3: sum P50_61 {sum(w1[rk(t)] for t in S):.4f}e-6  sum net {sum(w3[rk(t)] for t in S):.4f} EUR  P(any) {e['any']/e['outcomes']:.5f}")
