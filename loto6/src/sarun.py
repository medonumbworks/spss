#!/usr/bin/env python3
"""Runs src/sa.c for several lam and seeds (4 at a time), counts any prize exactly with src/eval.c, logs to results.json. usage: sarun.py V.f32 tag lams seeds seconds restarts"""
import sys,json,subprocess,os; sys.path.insert(0,'src'); from concurrent.futures import ThreadPoolExecutor
from search import log,SP
v,tag,lams,seeds,sec,nr=sys.argv[1],sys.argv[2],sys.argv[3].split(','),sys.argv[4].split(','),sys.argv[5],sys.argv[6]
def run(j):
    l,s=j; r=json.loads(subprocess.run([SP+'/sa',v,'20',l,s,sec,nr],capture_output=True,text=True).stdout); f=f'{SP}/e_{tag}_{l}_{s}.txt'; open(f,'w').write('\n'.join(' '.join(map(str,t)) for t in r['tickets'])); e=json.loads(subprocess.run([SP+'/eval',f],capture_output=True,text=True).stdout); os.remove(f); r.update(tag=tag,method='annealing with number swaps',sec1=float(sec),anyprize=e['cum']['3']/e['outcomes'],covered=e['cum']['3']//39,cum4=e['cum']['4']//39,V=os.path.basename(v)); return r
with ThreadPoolExecutor(4) as p:
    for r in p.map(run,[(l,s) for l in lams for s in seeds]): log(r); print("lam %.2g seed %d F %.5f sum V %.5f pairs %d numbers %d any prize %.4f %% (4+: %d draws) restarts %.5f..%.5f"%(r['lam'],r['seed'],r['F'],r['sumV'],r['pairs'],r['numbers'],100*r['anyprize'],r['cum4'],min(r['restarts']),max(r['restarts'])),flush=True)
