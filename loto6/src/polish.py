#!/usr/bin/env python3
"""Exact polishing: starts from the best sets of a tag and improves  sum V + lam*(draws with a prize, counted exactly)  with src/opt.c phase 2. usage: polish.py tab.npz fromtag totag seconds lam[:from_lam:rank],..."""
import sys,json,subprocess,secrets; sys.path.insert(0,'src'); from search import *
tab,fr,to,sec=sys.argv[1:5]; V=np.load(tab)['V'].astype(float); f=f'{SP}/cand_{to}.bin'; n=candfile(V,0,mask(),2000000,f); L=json.load(open('results.json'))
def run(j):
    a=j.split(':'); l=float(a[0]); fl=float(a[1]); k=int(a[2]); r0=sorted((r for r in L if r['tag']==fr and r['lam']==fl),key=lambda r:-r['F'])[k]; st=f'{SP}/st_{to}_{a[1]}_{k}_{a[0]}.txt'; open(st,'w').write('\n'.join(' '.join(map(str,t)) for t in r0['tickets'])); sd=secrets.randbits(62)
    p=subprocess.run([SP+'/opt',f,str(n),'20',a[0],str(sd),'0',sec,st],capture_output=True,text=True)
    if p.returncode: return dict(err=p.returncode,j=j)
    r=json.loads(p.stdout); r.update(tag=to,method='exact polishing',start=[fr,fl,r0['seed']],seed=sd,lam=l,before=[r0['sumV'],r0['covered']]); return r
with ThreadPoolExecutor(4) as p:
    for r in p.map(run,sys.argv[5].split(',')):
        if 'err' in r: print("failed",r); continue
        log(r); print("lam %.1e from %s: sum V %.5f -> %.5f, any prize %.4f -> %.4f %%  moves %d numbers %d"%(r['lam'],r['start'][1],r['before'][0],r['sumV'],100*r['before'][1]/N6,100*r['covered']/N6,r['moves'],r['numbers']),flush=True)
