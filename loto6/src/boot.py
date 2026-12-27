#!/usr/bin/env python3
"""Bootstrap refits of the chosen crowd models on resampled draws (restartable). usage: boot.py jobs.json out.jsonl ; job = [name, groups, extra, tau, taub, eps, seed]; seed 0 = all draws once, seed -1 / -2 = every second draw (odd / even) for the split-half test.
Recency: the tier means are multiplied by exp(c_k * (repeats from the previous draw - 0.8)), c = -0.0197, -0.0314, -0.040 (tier 3 and 4 from results/recency.txt, tier 5 extrapolated), i.e. counts are cleaned before the fit."""
import os; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys; sys.path.insert(0,'src'); from crowdfit import *
from multiprocessing import Pool
def repeats(d,D):
    al=pd.read_csv('data/draws.csv'); pos={a:i for i,a in enumerate(al.date)}; N=al[[f'n{i}' for i in range(1,7)]].values-1
    return np.array([len(set(N[pos[a]-1])&set(D[k])) for k,a in enumerate(d.date)])
def run(j):
    name,groups,extra,tau,taub,eps,seed=j; d,D,W,u=load(); r=repeats(d,D)-.8; W=W/np.exp(np.array([-.0197,-.0314,-.040])*r[:,None]); n=len(u); ix=np.arange(n) if seed==0 else np.arange(n)[np.arange(n)%2==(seed+2)] if seed<0 else np.random.default_rng(seed).integers(0,n,n)
    m=Model(D[ix],W[ix],u[ix],groups,tau=tau,taub=taub,extra=extra,nth=1); x=m.fit(iters=130,eps=eps); return dict(name=name,groups=groups,extra=extra,tau=tau,taub=taub,eps=eps,seed=seed,x=x.tolist(),loss=float(m.val),nit=int(m.nit))
if __name__=="__main__":
    jobs=json.load(open(sys.argv[1])); out=sys.argv[2]; done={json.dumps([r[k] for k in('name','groups','extra','tau','taub','eps','seed')]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    jobs=[j for j in jobs if json.dumps(j) not in done]; print(len(jobs),"jobs",flush=True)
    with Pool(4) as p, open(out,'a') as f:
        for r in p.imap_unordered(run,jobs): f.write(json.dumps(r)+"\n"); f.flush()
