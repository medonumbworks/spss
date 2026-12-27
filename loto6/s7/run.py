"""usage: run.py tag table K sys L lam1,lam2.. nseeds sec restarts ; 4 at a time, exact counts by src/eval.c over the expanded single tickets; appends to s7/results/runs.jsonl"""
import sys,json,subprocess,secrets,os,itertools,numpy as np; from concurrent.futures import ThreadPoolExecutor
SP='/tmp/claude-0/s/825534497922/scratchpad/l6'; from math import comb
tag,tab,K,sy,L,lams,ns,sec,nr=sys.argv[1:10]; TOP=np.memmap(SP+'/TOP.f32',np.float32,'r'); ALL=np.memmap(SP+'/ALL.f32',np.float32,'r'); rk=lambda t: sum(comb(x-1,i+1) for i,x in enumerate(sorted(t)))
def expand(S): return [t for s in S for t in ([list(x) for x in itertools.combinations(s,6)] if len(s)==7 else [s])]
def run(j):
    l,_=j; sd=str(secrets.randbits(62)); p=subprocess.run([SP+'/sa7',f'{SP}/{tab}.f32',K,sy,L,l,sd,sec,nr],capture_output=True,text=True); r=json.loads(p.stdout); T=expand(r['sets']); f=f'{SP}/x_{sd}.txt'; open(f,'w').write('\n'.join(' '.join(map(str,t)) for t in T)); e=json.loads(subprocess.run([SP+'/eval',f],capture_output=True,text=True).stdout); os.remove(f)
    r.update(tag=tag,table=tab,top=float(sum(TOP[rk(t)] for t in T)),all=float(sum(ALL[rk(t)] for t in T)),w5=e['cum']['5']//39,w4=e['cum']['4']//39,w3=e['cum']['3']//39,w51=e['cum'].get('5+1',e['cum'].get('51'))); return r
if __name__=="__main__":
    with ThreadPoolExecutor(4) as p:
        for r in p.map(run,[(l,s) for l in lams.split(',') for s in range(int(ns))]): open('s7/results/runs.jsonl','a').write(json.dumps(r)+'\n'); print("%s L%d lam %s TOP %.4f ALL %.4f sys %.4f nums %d share<=%d | 5+ %d 4+ %.4f %% 3+ %.3f %% | %.4f..%.4f"%(tag,r['L'],r['lam'],r['top'],r['all'],r['vsys'],r['numbers'],r['maxshare'],r['w5'],100*r['w4']/8145060,100*r['w3']/8145060,min(r['restarts']),max(r['restarts'])),flush=True)
