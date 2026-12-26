#!/usr/bin/env python3
"""Rebuild results.json: every stored search run with method, settings, seed and score (exact any-prize count, criterion-1 part w1 in 1e-6, net value w3 in EUR)."""
import glob, json, re, os, itertools, subprocess, sys, numpy as np
from math import comb
SP=sys.argv[1]; w1=np.fromfile(f"{SP}/T_w1.f32",dtype=np.float32); w3=np.fromfile(f"{SP}/T_w3.f32",dtype=np.float32); rk=lambda t: sum(comb(x-1,k+1) for k,x in enumerate(sorted(t))); runs=[]
def score(f):
    S=[list(map(int,l.split()))[1:8] for l in open(f) if l.strip()]
    if len(S) not in (25,30,40): return None
    mo=max(len(set(a)&set(b)) for a,b in itertools.combinations(S,2)); e=json.loads(subprocess.run([f"{SP}/cover","eval",f],capture_output=True,text=True).stdout)
    return dict(any_outcomes=e['any'],p_any=round(e['any']/e['outcomes'],7),w1=round(sum(float(w1[rk(t)]) for t in S),4),w3=round(sum(float(w3[rk(t)]) for t in S),4),max_overlap=mo)
def add(f,method,settings,seed):
    s=score(f)
    if s: runs.append(dict(method=method,settings=settings,seed=seed,score=s,file=f))
for f in sorted(glob.glob('results/pareto/p_*.txt')): add(f,"annealing, exact counts (opt.c)",dict(K3=int(re.findall(r'p_(\d+)',f)[0]),K1=0,seconds=80,T0=60000,T1=800),1)
for f in sorted(glob.glob('results/band/a*.txt')): add(f,"annealing, exact counts, floors (opt.c)",dict(F1=29.295,F3=15.295,start="mix0",seconds=70,T0=30000,T1=600),int(re.findall(r'a(\d+)',f)[0]))
for f in sorted(glob.glob('results/band/o_*.txt')): m=re.findall(r'o_(\d+)_(\d+)',f)[0]; add(f,"annealing, exact counts (opt.c)",dict(K1=2e6,K3=int(m[0]),seconds=105,T0=400000,T1=5000),int(m[1]))
for f in sorted(glob.glob('results/cover/mix*.txt')): i=int(re.findall(r'mix(\d)',f)[0]); add(f,"annealing on additive weights only (pack.c anneal)",dict(weights=[(1,0),(1,3),(1,10),(0,1)][i],iterations=4e8,T0=.01,T1=.0004),100+i)
for f,m,s in (('results/cover/sa_s1.txt',"annealing, exact counts, one ticket per move (cover.c)",1),('results/cover/opt_s5.txt',"annealing, exact counts (opt.c), any prize only",5),('results/cover/w3max_a.txt',"annealing on net value only",11)): add(f,m,{},s)
FAST={}
for l in glob.glob('results/fast/*.log')+glob.glob('results/long/*.log')+glob.glob('results/final/*.log'):
    h=open(l).readline(); m=re.match(r'K1 (\S+) K3 (\S+) iters (\S+) runs (\d+) seed (\d+)',h)
    if m:
        for r in range(int(m[4])): FAST[l[:-4]+f"_{r}.txt"]=dict(K1=float(m[1]),K3=float(m[2]),iterations=float(m[3]),pair_weight=.137,T0=.12,T1=.002,run=r),int(m[5])
for f in sorted(glob.glob('results/fast/*_*.txt')+glob.glob('results/long/*_*.txt')+glob.glob('results/final/f*_*.txt')):
    s,seed=FAST.get(f,(dict(note="schedule test, see notes"),None)); add(f,"fast annealing with pair stand-in, exact count at the end (pack.c anneal2)",s,seed)
for f in sorted(glob.glob('results/sym/*.txt')): m=re.findall(r'o(\d+)_(\w)_(\d)',f)[0]; add(f,"symmetry orbits (sym.c)",dict(group_order=int(m[0]),objective="any prize only" if m[1]=='a' else "K1=2 K3=10"),int(m[2])+1)
for f in sorted(glob.glob('results/final/p*.txt')): j=json.load(open(f+'.json')) if os.path.exists(f+'.json') else {}; add(f,"full-neighbourhood search (lns2.c)",{k:j.get(k) for k in('one_swap_optimal',)},j.get('seed'))
extra=[dict(method="LP over all tickets, column generation (lp_pack.py)",target=t,result={k:v for k,v in json.load(open(f'results/lp/{t}x.json')).items() if k in('scale','lp','upper_bound','annealing','top30','columns','seconds')}) for t in('w1','w3')]
extra.append(dict(method="integer programme on LP columns (HiGHS, 1 thread, 600 s)",target="w3",result="no feasible set found; bound on these columns 16.0339"))
if os.path.exists('results/lp/w3x_cuts.json'): j=json.load(open('results/lp/w3x_cuts.json')); extra.append(dict(method="LP with clique cuts (lp_cuts.py)",target="w3",result={k:j[k] for k in('bound','columns','cuts','seconds')}))
json.dump(dict(note="w1 = sum of P(6+1 prize >= 50,000 EUR) in 1e-6, w3 = expected net EUR of the 30 tickets from the regular tiers, both for the draw of 2026-12-26 under the averaged popularity model",runs=runs,bounds=extra,tiny_lottery_test=open('results/test_optimiser.txt').read().split('\n') if os.path.exists('results/test_optimiser.txt') else None),open('results.json','w'),indent=0)
print(len(runs),"runs stored")
