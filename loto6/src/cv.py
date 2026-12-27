#!/usr/bin/env python3
"""3-fold cross-validation of crowd models; every held-out draw is predicted by a model that has not seen it. usage: cv.py jobfile outfile"""
import os; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys; sys.path.insert(0,'src'); from crowdfit import *
from multiprocessing import Pool
def run(j):
    name,groups,extra,tau,taub,eps,fold=j; d,D,W,u=load(); ix=np.arange(len(u)); te=ix%3==fold; t=time.time()
    m=Model(D[~te],W[~te],u[~te],groups,tau=tau,taub=taub,extra=extra,nth=1); x=m.fit(iters=90,eps=eps); mu,_,e=m.mu(x,D[te],u[te]); la=m.split(x)[-1]; ll=nbll(W[te],mu,la).sum(0)
    return dict(name=name,groups=groups,extra=extra,tau=tau,taub=taub,eps=eps,fold=fold,test_ll=ll.tolist(),eps_fit=float(e),kappa=float(np.exp(m.split(x)[-2])),sd3=float(np.std(np.log(W[te][:,0]/mu[:,0]))),idx=ix[te].tolist(),mu=mu.tolist(),sec=round(time.time()-t,1))
if __name__=="__main__":
    jobs=json.load(open(sys.argv[1])); out=sys.argv[2]; done={json.dumps([r[k] for k in('name','groups','extra','tau','taub','eps','fold')]) for r in map(json.loads,open(out))} if os.path.exists(out) else set()
    jobs=[j for j in jobs if json.dumps(j) not in done]; print(len(jobs),"jobs",flush=True)
    with Pool(4) as p, open(out,'a') as f:
        for r in p.imap_unordered(run,jobs): f.write(json.dumps(r)+"\n"); f.flush()
