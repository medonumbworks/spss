#!/usr/bin/env python3
"""Runs src/opt.c for a grid of lam values and seeds, 3 processes at a time, restartable; every run goes to results.json. usage: search.py tables.npz tag "lam,lam,.." "seed,seed,.." sec1 sec2 [ncand]"""
import sys,os,json,subprocess,time; sys.path.insert(0,'src'); from crowdlib import *; from exclude import mask
from concurrent.futures import ThreadPoolExecutor
def candfile(V,lam,ex,n,path):
    """candidates sorted by V; a ticket must be able to matter: the best n by V"""
    W=np.where(ex,-1e9,V); o=np.argpartition(-W,n)[:n]; o=o[np.argsort(-W[o],kind='stable')]; o=o[W[o]>-1e8]; A=alltickets()[o].astype(np.int64); c=np.zeros(len(o),dtype=[('m','u8'),('v','f8')]); c['m']=(1<<A).sum(1); c['v']=W[o]; c.tofile(path); return len(o)
def log(r):
    p='results.json'; L=json.load(open(p)) if os.path.exists(p) else []; L.append(r); json.dump(L,open(p+'.tmp','w')); os.replace(p+'.tmp',p)
if __name__=="__main__":
    tab,tag,lams,seeds,t1,t2=sys.argv[1],sys.argv[2],[float(x) for x in sys.argv[3].split(',')],[int(x) for x in sys.argv[4].split(',')],sys.argv[5],sys.argv[6]; n=int(sys.argv[7]) if len(sys.argv)>7 else 1500000
    V=np.load(tab)['V'].astype(float); ex=mask(); f=f'{SP}/cand_{tag}.bin'; n=candfile(V,0,ex,n,f); print("candidates",n,flush=True); done={(r['tag'],r['lam'],r['seed']) for r in (json.load(open('results.json')) if os.path.exists('results.json') else [])}
    jobs=[(l,s) for s in seeds for l in lams if (tag,l,s) not in done]
    def run(j):
        l,s=j; r=json.loads(subprocess.run([SP+'/opt',f,str(n),'20',repr(l),str(s),t1,t2],capture_output=True,text=True).stdout); r.update(tag=tag,method='ruin-recreate annealing + exact',sec1=float(t1),sec2=float(t2),ncand=n,table=tab,seed=s,lam=l); return r
    with ThreadPoolExecutor(4) as p:
        for r in p.map(run,jobs): log(r); print("lam %.1e seed %d  sum V %.5f  any prize %.4f %%  numbers %d  obj %.5f  iter %d moves %d"%(r['lam'],r['seed'],r['sumV'],r['covered']/N6*100,r['numbers'],r['obj'],r['iter'],r['moves']),flush=True)
